# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Make figures (spec 004 Story 4; FR-042, FR-045; contract §10): the project's figures folder of a run and the call
of `kdic.make_figures` through the engine door, on the worker. No drawing code lives here: the screen calls the same
function as `k-dic figures`, so both give the same files (SC-011).

The worker reports an exception only as a sentence, so the call is wrapped: a `FiguresRefused` comes back as a value
holding the engine's refusal objects, which the screen shows in their four parts (FR-005); a cancel still raises
the engine's `Cancelled`, so the folder keeps no manifest (FR-019).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kdic_gui.screens.analyse.model import refusals as R


@dataclass(frozen=True)
class FiguresOutcome:
    figure_set: object | None          # the engine's FigureSet when done
    refused: BaseException | None      # the engine's FiguresRefused when refused


def figures_dir(project, run_dir: Path) -> Path:
    """`<project>/figures/<run folder name>/`, beside exports/ and reports/ (contract §5)."""
    return project.root / "figures" / Path(run_dir).name


def figures_call(engine):
    """The worker's call: `make_figures` with refusals returned as a value. Raises EngineUnavailable when the
    engine of this build has no figure function (lane FIG)."""
    call = engine.get("make_figures")
    refused = engine.exception("FiguresRefused")

    def run(run_dir, out, floor_run=None, units="px", cancel=None, progress=None) -> FiguresOutcome:
        try:
            return FiguresOutcome(call(run_dir, out, floor_run=floor_run, units=units, cancel=cancel,
                                       progress=progress), None)
        except refused as exc:
            return FiguresOutcome(None, exc)

    return run


def figure_units(outcome, shown_length: str) -> tuple[str, str]:
    """(the figures' length unit, the words for it): mm for a run with an image scale (RQ7a item 1, D-166c) unless px
    is the unit shown on Results; px for a run without a scale (the engine refuses mm then)."""
    scale = getattr(getattr(outcome, "display", None), "scale", None)
    if scale is None or not scale.given:
        return "px", " Lengths in the figures: in px (this run has no image scale)."
    if shown_length == "px":
        return "px", " Lengths in the figures: in px (the unit shown on Results)."
    return "mm", " Lengths in the figures: in mm."


def floor_refusal(outcome):
    """The refusal for a run analysed with static images, or None (FR-029, Story 4 scenario 5; review round 2 W5).
    The session measures the floor in memory and the run folder does not record it (plan C3), so `make_figures`
    gets no floor run and every figure would say "noise floor: not measured (no static images)": false here. Until
    C3, or a contract parameter that prints "noise floor: not attached to this run", the button makes none."""
    spec, floor = getattr(outcome, "spec", None), getattr(outcome, "floor", None)
    n = len(getattr(spec, "static_images", None) or ()) or getattr(floor, "n_static", 0) or 0
    if floor is None and n == 0:
        return None
    statics = f"{n} static image{'s' if n != 1 else ''}" if n else "static images"
    if floor is not None and floor.status == "measured":
        what = "its noise floor was measured in this session and is not recorded with the run folder, so the " \
               "figures cannot attach it"
    elif floor is not None:
        what = f"the session's floor step gave \"noise floor: {floor.status}\", which is not recorded with the " \
               "run folder"
    else:
        what = "they are not recorded with the run folder"
    return R.own("a figure's notes state the run's noise floor as it is: from a floor run folder, or not measured "
                 "because the run has no static images (FR-029)",
                 f"this run was analysed with {statics}; {what}, and every figure would say \"noise floor: not "
                 "measured (no static images)\".",
                 "Analyse the static images as a floor run with this run's settings (k-dic analyse), then make the "
                 "figures from the command line: k-dic figures <run folder> --floor <floor run folder>.",
                 "Make figures attaches the floor itself once the project records the floor run with the run (plan "
                 "C3); a run without static images makes figures here as before.")


def written_text(project, figure_set) -> str:
    out = Path(figure_set.out)
    try:
        where = out.relative_to(project.root).as_posix()
    except ValueError:
        where = out.name
    names = ", ".join(f.name for f in figure_set.figures)
    return f"Written: {len(figure_set.figures)} figures in {where}: {names}; index: {Path(figure_set.index).name}"


def log_figures(project, run_dir: Path, figure_set) -> None:
    project.log("make_figures", run=Path(run_dir).name, path=str(figure_set.out),
                figures=[f.name for f in figure_set.figures])
