# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Open training project and Restore on the engine worker (lead ruling 111 (b), SC-010): the training folder is
checked and loaded, the member's training project made or opened, its working images copied (and, for Restore, the
changed ones copied back), read and hashed, its input and its suggested ROI written, and what the window then shows is
returned. The window's thread only shows it (views/training_view.py), as a folder's open does (ruling 100 (a)(1))."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kdic_gui.screens.analyse.model import persist
from kdic_gui.screens.analyse.model import training as T
from kdic_gui.screens.analyse.model.project import Project
from kdic_gui.screens.analyse.model.recovered import Recovered, recover_runs
from kdic_gui.screens.analyse.model.roi import RoiShape
from kdic_gui.screens.analyse.model.series import open_folder


@dataclass(frozen=True)
class TrainingOpened:
    project: Project
    tp: T.TrainingProject
    folder: Path
    series: object
    sha256: dict
    settings: object                    # the suggested settings
    rect: tuple                         # the suggested ROI, written into project.json with its images
    changed: tuple[str, ...]            # working images that differ from the shipped ones
    reference_status: str
    restored: tuple[str, ...] | None    # Restore: the images copied back; None for Open
    forms: dict                         # the paths the window compares, resolved here (persist.use_forms)
    recovered: Recovered | None = None  # its run folders not in project.json, listed at this open (ruling 133 (a)(2))


def open_training(engine, projects_root, created_by: dict, known: tuple = (), restore: bool = False) -> TrainingOpened:
    """On the engine worker. `known`: the paths the window's values were set with (ProjectIO.known_paths at the
    press). TrainingRefused, ProjectRefused and SeriesOpenRefused are raised for the window to show."""
    restored = None
    if restore:     # the training project itself, never the member's own project opened since (audit GA-4); its
        proj, tp = T.open_training(projects_root, created_by=created_by)      # images are copied back before they
        restored = tuple(T.restore(proj, tp))                                 # are read
    proj, tp = T.open_training(projects_root, created_by=created_by)
    recovered = recover_runs(proj, engine)
    folder = proj.root / T.WORK_IMAGES
    series = open_folder(engine, folder)
    sha = {f.name: f.sha256 for f in series.frames}
    proj.add_input(folder, "folder", sha)
    rect = tuple(proj.doc["roi"]["rect"])
    images = persist.stamp(folder, sha)       # the suggested ROI, set with these images (as the window wrote it)
    proj.set_sections({"roi": RoiShape.rectangle(*rect).to_dict(),
                       persist.STAMPS: {**persist.stamps_of(proj.doc), "roi": images}})
    stamps = [s["path"] for s in persist.stamps_of(proj.doc).values() if isinstance(s, dict)
              and isinstance(s.get("path"), str)]
    return TrainingOpened(proj, tp, folder, series, sha, tp.suggested_settings(engine), rect,
                          tuple(T.working_changes(proj, tp)), T.reference_run_status(tp), restored,
                          persist.forms([*known, str(folder), *stamps]), recovered)
