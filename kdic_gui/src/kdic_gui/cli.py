"""The command `kdic-gui` and the kdic-gui.exe launcher: the window, or one of --version, --about, --smoke,
--verify-install, --training-check, --training-reference.

Exit codes: 0 success; 1 a failed check (--smoke problems, --verify-install mismatch, a training check that does not
reproduce the release's reference run or cannot run, a reference run not made); 2 a usage error.
Qt is imported only when the window or the smoke needs it, so --version and --verify-install start fast.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Sequence

import kdic_gui
from kdic_gui import APP_NAME, __version__


class _Parser(argparse.ArgumentParser):
    """The description names kdic.release's label (lead ruling 78 (c)); it is read only when help is shown, so that
    --version and --verify-install start without loading the engine."""

    def format_help(self) -> str:
        self.description = f"{APP_NAME} desktop application ({kdic_gui.LABEL})"
        return super().format_help()


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="kdic-gui")
    parser.add_argument("--version", action="version", version=f"kdic-gui {__version__}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--about", action="store_true", help="print the About text (version, code identities)")
    mode.add_argument("--smoke", action="store_true",
                      help="start, open the main window offscreen, close; print a JSON report; exit 1 on a problem")
    mode.add_argument("--verify-install", nargs="?", const="", metavar="ROOT",
                      help="check every installed file against the bundle's SHA256SUMS (default: this bundle); "
                           "exit 1 with the first mismatch")
    mode.add_argument("--training-check", nargs="?", const="", metavar="TRAINING",
                      help="run the training project and compare every number with the release's reference run "
                           "(D-65a; default: this installation's training folder); exit 1 unless it reproduces it")
    mode.add_argument("--training-reference", metavar="TRAINING",
                      help="make the release's training reference run in TRAINING, a staged copy of the training "
                           "project (D-109d: the release makes it with the frozen bundle); exit 1 unless it is made")
    parser.add_argument("--json-out", metavar="PATH",
                        help="also write the --smoke, --verify-install, --training-check or --training-reference "
                             "report here")
    return parser


def bundle_root() -> Path | None:
    """The folder holding kdic-gui.exe and SHA256SUMS when running frozen, else None."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return None


def _write_json(path: str | None, report: dict) -> None:
    if path:
        Path(path).write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


def _verify(root_arg: str, json_out: str | None) -> int:
    from kdic_gui.install_check import verify_install  # noqa: PLC0415
    root = Path(root_arg) if root_arg else bundle_root()
    if root is None:
        print("kdic-gui: --verify-install: not a frozen bundle; give the bundle folder (ROOT)", file=sys.stderr)
        return 2
    result = verify_install(root)
    print(result.text())
    _write_json(json_out, result.as_dict())
    return 0 if result.ok else 1


def _training_check(training_arg: str, json_out: str | None) -> int:
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    from kdic_gui import training_install  # noqa: PLC0415
    from kdic_gui.numba_watch import watch  # noqa: PLC0415
    training = Path(training_arg) if training_arg else training_install.default_training()
    work = Path(tempfile.mkdtemp(prefix="kdic_training_check_"))      # never inside the install or training folder
    try:
        with watch() as compiles:                                     # ruling 82 (d): what the run compiled
            report = training_install.run_check(training, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report["numba_compiles"] = compiles
    print(training_install.text(report))
    _write_json(json_out, report)
    return 0 if report["ok"] else 1


def _training_reference(training: str, json_out: str | None) -> int:
    from kdic_gui import training_reference  # noqa: PLC0415
    from kdic_gui.numba_watch import watch  # noqa: PLC0415
    with watch() as compiles:                                         # ruling 82 (d): the build's cache fill reads it
        report = training_reference.make_reference(Path(training))
    report["numba_compiles"] = compiles
    print(training_reference.text(report))
    _write_json(json_out, report)
    return 0 if report["status"] == "made" else 1


def _smoke(t_main: float, json_out: str | None) -> int:
    from kdic_gui.smoke import run_smoke  # noqa: PLC0415
    report = run_smoke(t_main)
    _write_json(json_out, report)
    print(json.dumps({k: report[k] for k in ("ok", "problems", "result", "timing")}, indent=1, ensure_ascii=False))
    return 0 if report["ok"] else 1


def gui_thread_priority(raised: bool) -> None:
    """The calling (GUI) thread a step above normal, or back to normal (lead ruling 283 (b)). Qt's HighPriority is
    Windows' THREAD_PRIORITY_ABOVE_NORMAL (read back with GetThreadPriority, unit T9-PERF-F2). Why: while the
    engine's parallel kernels keep every core busy, a GUI thread at normal priority was ready but not run for up to
    0.16 s (unit T9-PERF-F's notes)."""
    from PySide6.QtCore import QThread  # noqa: PLC0415
    QThread.currentThread().setPriority(QThread.Priority.HighPriority if raised else QThread.Priority.NormalPriority)


def run_window() -> int:
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from kdic_gui.gui_gc import GuiThreadGC  # noqa: PLC0415
    from kdic_gui.shell.engine_load import EngineLoad  # noqa: PLC0415
    from kdic_gui.shell.window import MainWindow  # noqa: PLC0415
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    guard = GuiThreadGC(app)            # before any worker thread starts (review round 1, RB2)
    gui_thread_priority(raised=True)
    try:
        window = MainWindow(deferred=True)      # shown before the engine is imported (lead ruling 96 (c))
        load = EngineLoad(window)
        load.loaded.connect(window.start_screens)
        window.show()
        return app.exec()
    finally:
        gui_thread_priority(raised=False)
        guard.stop()


def _ensure_streams() -> None:
    """The windowed launcher (kdic-gui.exe) started from Explorer has no stdout or stderr."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    t_main = time.perf_counter()
    _ensure_streams()
    args = build_parser().parse_args(argv)
    if args.verify_install is not None:
        return _verify(args.verify_install, args.json_out)
    if args.training_check is not None:
        return _training_check(args.training_check, args.json_out)
    if args.training_reference is not None:
        return _training_reference(args.training_reference, args.json_out)
    if args.smoke:
        return _smoke(t_main, args.json_out)
    if args.about:
        from kdic_gui.about import about_text  # noqa: PLC0415
        print(about_text())
        return 0
    return run_window()
