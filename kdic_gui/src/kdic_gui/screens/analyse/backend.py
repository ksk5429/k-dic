# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The Analyse screen's only door to the engine and to record checking (lead ruling 1; contracts/).

`Engine` reads the names of `contracts/kdic_engine_api.md` from `kdic` (that is, `kdic.api`), and nothing else. A
name that has not landed yet (lane API) is refused in words naming the name and its lane; it is never faked.
`Verifier` does the same for `kdic_acquire.verify` (`contracts/kdic_acquire_api.md`). The dev-only switch
`KDIC_GUI_FAKE_ENGINE=1` loads the test fakes from a source checkout (refused in a frozen build); screens then say
"FAKE ENGINE (development only): numbers are not K-DIC's".
"""
from __future__ import annotations

import gc
import importlib
import os
import sys
import threading
from pathlib import Path
from typing import Any, Mapping

FAKE_BANNER = "FAKE ENGINE (development only): numbers are not K-DIC's"

# contract name -> the lane that delivers it (contracts/kdic_engine_api.md; LAB_RELEASE_WEEK.md lane API)
ENGINE_NAMES: dict[str, str] = {
    **{n: "S1 (BUILT)" for n in ("AnalysisSettings", "ROI", "Mask", "Scale", "Reference", "Subset", "ShapeFunction",
                                  "Interpolant", "Criterion", "Acceptance", "Seeding", "Propagation", "StrainMethod",
                                  "QOIProcessing", "Execution", "lattice", "line", "points")},
    "advise": "S5 (BUILT)",
    "StrainSpec": "API", "advisor_noise": "API", "open_series": "API", "SeriesRefused": "API", "Refusal": "API",
    "preview_points": "API", "check_run": "API", "run_analysis": "API", "run_state": "API",   # ruling 60 (a)
    "export_result": "API", "load_result": "API", "Cancelled": "API", "RefusedError": "API",
    "strain": "API", "noise_floor": "API", "report_run": "API", "replay_run": "API", "release_info": "API",
    "STATUS_NAMES": "API",
    "save_floor": "S8 (BUILT)",                                # kdic-noise-floor/1 beside the run (RQ7a item 2)
    "scope_label": "SCOPE-LINE",                               # a run folder's output label (its scope state)
    "frame_reports": "TRAIN8 RQ7b", "flag_names": "TRAIN8 RQ7b",    # finished frames and flag bits, read-only
    "flag_register": "TRAIN8 T8-FLAGS",                        # the flag bits' classes and words (flag_register())
    "verify_show": "S1 (BUILT)",                               # contract §12: the build's verification status (FR-026)
    "make_figures": "FIG", "FiguresRefused": "FIG",            # spec 004 (lane FIG); the facade lists them (C4)
}
VERIFY_NAMES = ("verify_record", "image_notes")


class EngineUnavailable(RuntimeError):
    """A contract name the installed engine does not provide yet."""

    def __init__(self, name: str, lane: str | None = None, module: str = "kdic") -> None:
        self.name, self.lane = name, lane or ENGINE_NAMES.get(name, "API")
        super().__init__(f"{module}.{name} is not in this build yet (lane {self.lane}), so this step cannot run")


class _Never(Exception):
    """Stands in for an engine exception type that is not in this build; never raised."""


class Engine:
    """Contract names of the engine, read from a namespace (`kdic`, or the fake module)."""

    def __init__(self, namespace: Any, *, fake: bool = False) -> None:
        self._ns, self.fake = namespace, fake

    def has(self, name: str) -> bool:
        if name not in ENGINE_NAMES:
            return False
        try:
            getattr(self._ns, name)
        except AttributeError:
            return False
        return True

    def get(self, name: str) -> Any:
        if name not in ENGINE_NAMES:
            raise AttributeError(f"{name!r} is not a name of the GUI's engine contract (contracts/kdic_engine_api.md)")
        try:
            return getattr(self._ns, name)
        except AttributeError:
            raise EngineUnavailable(name) from None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return self.get(name)

    def exception(self, name: str) -> type[BaseException]:
        return self.get(name) if self.has(name) else _Never

    def first_run_compiles(self) -> bool | None:
        """On the engine worker: True when the engine's next run compiles its kernels first (no cache entry for its
        top-level dispatchers; lead ruling 96 (c)), False when it does not, None when not known (`model.firstrun`).
        The fake engine answers with its `first_run_compiles()` when a test gives it one, else False."""
        if self.fake:
            probe = getattr(self._ns, "first_run_compiles", None)
            return probe() if callable(probe) else False
        from kdic_gui.screens.analyse.model import firstrun  # noqa: PLC0415
        return firstrun.first_run_compiles()

    def load(self) -> tuple[str, ...]:
        """On the engine worker, before its first job (`worker.EngineWorker`; never the GUI thread): import what a
        first run would otherwise import during its analysis, then freeze it (`_load_engine`); the names loaded. A
        fake engine has nothing to load."""
        return () if self.fake else _load_engine()

    def status_text(self, code: int) -> str:
        names = getattr(self._ns, "STATUS_NAMES", None) if self.has("STATUS_NAMES") else None
        if names and int(code) in names:
            return str(names[int(code)])
        return "converged" if int(code) == 0 else f"failed (status code {int(code)})"


class Verifier:
    """`kdic_acquire.verify`'s contract names (verify_record, image_notes)."""

    def __init__(self, module: Any, *, fake: bool = False) -> None:
        self._mod, self.fake = module, fake

    def has(self, name: str) -> bool:
        return self._mod is not None and name in VERIFY_NAMES and hasattr(self._mod, name)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in VERIFY_NAMES:
            raise AttributeError(f"{name!r} is not a name of contracts/kdic_acquire_api.md")
        if not self.has(name):
            raise EngineUnavailable(name, "ACQ (kdic_acquire in the build: T017, T018)", module="kdic_acquire.verify")
        return getattr(self._mod, name)


def flag_register() -> Any:
    """The engine's register of the flag bits' classes and words (`kdic.flag_register`, the module kdic.flag_words;
    lead ruling 251 (b)1): the window's quality, run-count and live-map modules read it here, never from kdic. It is
    the same for the real and the fake engine (the fake re-exports it) and is read at call time."""
    import kdic  # noqa: PLC0415 - the engine loads on first use, never at shell start
    return kdic.flag_register


def real_engine() -> Engine:
    import kdic  # noqa: PLC0415 - the engine loads on first use, never at shell start
    _freeze_loaded()
    return Engine(kdic)


_FROZEN: list[int] = []


def _freeze_loaded() -> None:
    """Once the engine has loaded, the objects then alive (its modules, numba's, Qt's) leave the cyclic collector's
    reach (`gc.freeze`): a generation-2 collection set off later, on the engine worker or the GUI thread, then scans
    only what came after. Unfrozen, numba's first-run imports set one off that held the GIL for 0.08-0.11 s over the
    whole heap (SC-010; lead ruling 89 (f)). Done once per process, after a collection, so no garbage is frozen."""
    if not _FROZEN:
        gc.collect()
        gc.freeze()
        _FROZEN.append(gc.get_freeze_count())


# What a first run imports that the screen's construction has not (unit T8-RESP2, lead ruling 255 (c); measured on
# lane/robust 2c1d7dd7 with the window's probe: 22 engine modules and 73 of numba's, on the engine worker, 1.7 to 2.3 s
# into the first run): the engine loads its modules on first use (lead ruling 124 (b)), so the robust run, its report
# and the neighbour correlation came in during the first analysis, and numba imported its implementation registries
# when the first kernel was read from the cache. `NUMBA_REGISTRIES` names that second part.
# kdic.robust.light_floor joined at lane/train9 de6da210 (unit T9-WIN-F, lead ruling 295 (c) 5): the robust matching
# imports it on first use. A module of kdic/robust, kdic/metrology, kdic/post or kdic/report that these names do not
# bring in fails the window's tests by name, unless the test names it with a reason (unit SMALL-WIN, ruling 296 (d) 1:
# on 30c404ca no window run, export or Save report imported another module of those folders; the names stay 23).
ENGINE_MODULES = (
    "kdic.robust.run", "kdic.robust.ladder", "kdic.robust.marks", "kdic.robust.neighbours", "kdic.robust.patches",
    "kdic.robust.ambiguity", "kdic.robust.finish", "kdic.robust.light_floor", "kdic.robust.matching",
    "kdic.robust.noise_choice", "kdic.robust.notes", "kdic.robust.preflight", "kdic.robust.preflight_measure",
    "kdic.robust.progress", "kdic.robust.summary", "kdic.robust_matching", "kdic.metrology.linear_forms",
    "kdic.metrology.neighbour_rho", "kdic.metrology.propagate", "kdic.post.quality", "kdic.report.profile_marks",
    "kdic.report.run_report", "kdic.report.scope",
)
NUMBA_REGISTRIES = "numba: the CPU target's typing and implementation registries"
_FIRST_PRINT = "define double @func()\n{\n  ret double 1.23e+01\n}\n"     # numba's own locale-check module
_LOADED: dict = {}
_LOAD_LOCK = threading.Lock()


def _load_engine() -> tuple[str, ...]:
    """Import `ENGINE_MODULES`, have numba load the registries its first kernel needs (the refresh every compiled
    function makes before it is read from the cache), then freeze the objects alive (`gc.freeze`), once per process;
    the names loaded.

    Why (SC-010; plans/logs/T8-RESP2.md). Left to the first run, these imports fell inside its analysis: under the
    tests (no bytecode) one module compiled from source held the GIL for 0.08 s, and for a user and the tests alike
    a generation-2 collection set off there scanned the engine's freshly imported modules, which `_freeze_loaded`
    could not freeze because they did not exist yet: 0.08 to 0.10 s more, and again on every later such collection
    during a run, on the worker or the GUI thread. No collection comes before this freeze, unlike `_freeze_loaded`:
    this is the worker's thread, where a collection must never start (`kdic_gui.gui_gc`, review RB2); the garbage
    of the second since that collection stays frozen, once.

    While it runs, a collection that starts (the GUI timer's step, `kdic_gui.gui_gc`) first freezes what the load has
    made (`_freeze_at_collection`; unit T9-PERF): the load makes about 250 000 objects, and a step over them held the
    GUI thread 0.078 to 0.125 s. It freezes a part of what the freeze at the end freezes anyway.

    First it prints a small LLVM module on this thread (`_FIRST_PRINT`; unit T9-PERF-F). The thread's first LLVM text
    print is slow in the window's process (0.04 to 0.14 s). Left to numba's locale check at NRT's first compile,
    inside the target's refresh, it held the GUI thread for its whole length (0.05 to 0.11 s; the cause is inferred,
    not shown: a C runtime lock the GUI thread's float rounding waits on). Made first, it held the GUI in no
    diagnosis run, and the refresh's print was then quick. It changes no result: the module is thrown away."""
    with _LOAD_LOCK:
        if not _LOADED:
            gc.callbacks.append(_freeze_at_collection)
            try:
                import llvmlite.binding as llvm  # noqa: PLC0415 - with the engine, never at shell start
                str(llvm.parse_assembly(_FIRST_PRINT))      # this thread's first LLVM print, before the refresh
                for name in ENGINE_MODULES:
                    importlib.import_module(name)
                from numba.core.registry import cpu_target  # noqa: PLC0415 - with the engine, never at shell start
                cpu_target.typing_context.refresh()
                cpu_target.target_context.refresh()
            finally:
                gc.callbacks.remove(_freeze_at_collection)
            gc.freeze()
            _LOADED.update(names=ENGINE_MODULES + (NUMBA_REGISTRIES,), thread=threading.get_ident(),
                           frozen=gc.get_freeze_count())
        return _LOADED["names"]


def _freeze_at_collection(phase: str, info: dict) -> None:
    """A gc callback during the engine's load: at a collection's start, freeze the objects alive (no collection)."""
    if phase == "start":
        gc.freeze()


def engine_loaded() -> dict:
    """What `_load_engine` did in this process: "names", the "thread" it ran on and the objects "frozen" after it;
    empty while it has not ended."""
    return dict(_LOADED)


def real_verifier() -> Verifier:
    try:
        module = importlib.import_module("kdic_acquire.verify")
    except ImportError:
        module = None
    return Verifier(module)


def _fakes_dir() -> Path:
    if getattr(sys, "frozen", False):
        raise RuntimeError("the fake engine is for development only and is not part of a frozen build")
    tests = Path(__file__).resolve().parents[4] / "tests"
    if not (tests / "fakes" / "engine.py").is_file():
        raise RuntimeError(f"the fake engine (development only) needs a source checkout; {tests} has no fakes")
    return tests


def _load_fake(module: str):
    tests = str(_fakes_dir())
    if tests not in sys.path:
        sys.path.insert(0, tests)
    return importlib.import_module(module)


def _fake_wanted(environ: Mapping[str, str]) -> bool:
    return environ.get("KDIC_GUI_FAKE_ENGINE", "") not in ("", "0")


def default_engine(environ: Mapping[str, str] = os.environ) -> Engine:
    if _fake_wanted(environ):
        return Engine(_load_fake("fakes.engine"), fake=True)
    return real_engine()


def default_verifier(environ: Mapping[str, str] = os.environ) -> Verifier:
    if _fake_wanted(environ):
        return Verifier(_load_fake("fakes.verify"), fake=True)
    return real_verifier()
