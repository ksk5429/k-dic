"""Opening a run plan's devices through the registry: ``run.open_devices``, moved out of run.py (the 400-line limit,
KR-155)."""
from __future__ import annotations

from typing import Any, Callable

from . import clock as ck
from . import registry
from .plan import RunPlan
from .refusal import refuse

# The camera_options keys a plan may set (lead ruling 227 (d), KA-1a): the keys plans write today, which are the
# simulated camera's raster (cli.training_template). Every other key is refused before any device is opened.
PLAN_CAMERA_OPTIONS = frozenset({"width", "height"})
# Keys a camera's open takes from code but never from a plan, each with its rule and reason (D-1, D-3).
REFUSED_CAMERA_OPTIONS = {
    "writes": ("R-OUTPUT", "the settings K-DIC writes are named by camera_writes alone (D-70a), and a device option "
                           "never widens what reaches the camera"),
    "full_raster": ("R-QUAL", "the full-sensor raster the per-file check compares each image with is the camera's own; "
                              "that check is never overridden (FR-021), so a plan never sets it"),
    "transport": ("R-OUTPUT", "every connection to a real camera goes through K-DIC's own guarded transport; a plan "
                              "never supplies or replaces it"),
    "handshake": ("R-FORM", "the camera's control handshake is K-DIC's own, never a plan option"),
}


def check_camera_options(options: dict) -> None:
    """Refuse a plan's camera_options key that is not plan-settable, naming it (before any device is opened).
    Exported: a caller that opens a plan's camera itself, as the window's probe does, calls it first (KA-2)."""
    for key in options:
        if key in REFUSED_CAMERA_OPTIONS:
            rule, why = REFUSED_CAMERA_OPTIONS[key]
            raise refuse(rule, f"the plan carries camera_options.{key}; {why}")
        if key not in PLAN_CAMERA_OPTIONS:
            raise refuse("R-FORM", f"the plan carries camera_options.{key}, which a plan cannot set; a plan's "
                                   f"camera_options may hold only {', '.join(sorted(PLAN_CAMERA_OPTIONS))}")


def open_devices(plan: RunPlan, clock: ck.HostClock, *,
                 camera_open: Callable[[Callable[[], Any]], Any] | None = None) -> tuple[Any, Any]:
    """Open the plan's camera and DAQ through the registry (the DAQ is None for "traditional DIC: no DAQ time").
    A plan's camera_options pass only through PLAN_CAMERA_OPTIONS (KA-1a). A real camera's open also gets the plan's
    camera_writes as ``writes``: its PTP guard then lets a settings write reach the body only for those (D-70a;
    review r1, G3). A plan's own camera_options never name them. ``camera_open`` (ACQ-FIX 6): called with the
    camera's open, it opens the camera (``openwait.waiter``: a camera away at the open is waited for)."""
    check_camera_options(plan.camera_options)
    info, options = registry.get(plan.camera), dict(plan.camera_options)
    if not info.simulated:
        options["writes"] = tuple(plan.camera_writes)
    camera = info.open(clock, **options) if camera_open is None else camera_open(lambda: info.open(clock, **options))
    try:
        daq = registry.get(plan.daq).open(clock, **plan.daq_options) if plan.daq is not None else None
    except BaseException as exc:  # review bf1, W1-bf: the camera is closed, which sends it PriorityMode 0 (bench
        camera.close()            # fix b); where it could not be told, the error carries the camera's console line
        note = getattr(camera, "priority_release", None)
        if note and not note.get("released"):
            exc.add_note(f"camera: {note['text']}")
        raise
    return camera, daq
