"""`kdic-gui --smoke`: start, open the main window (offscreen unless QT_QPA_PLATFORM says otherwise), open About,
close, then run the numba self-test; report JSON.

The `result` part is what a frozen run must reproduce bit for bit from the source run (S9g C6): versions, label,
tabs, the code identities of kdic, kdic_gui and kdic_acquire (lead ruling 29 (d)), the self-test checksum, the
threading layer, kdic's list of held-back images as read through importlib.resources (PENDING_FIXES PKG G2) and the
page the Help tab opens first with the sha256 of its bytes (ruling 43 (d); a bundle without its Help pages fails).
`numba`, `numpy_simd` and `opencv` state the CPU target each compiled or dispatched for (D-109d; lead rulings
78 (b) and 81 (e)).
`timing` holds the
start-up time from process creation (bootloader included) to the shown window; `modules` lists every loaded
module path, so the build can check that each comes from the install folder or C:\\Windows (C6).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import time
from ctypes import wintypes
from importlib import resources
from pathlib import Path

from kdic_gui import LABEL, __version__

REQUIRED_TABS = ("Acquire", "Analyse", "Help")
# The acquisition core's plug-ins in this build (spec 002 T018): Training's simulated camera and DAQ, the a7 II, the 6212.
REQUIRED_BACKENDS = ("fake_camera", "fake_daq", "ni_usb6212", "sony_a7ii")
EXPECTED_CHECKSUM = "149997.5"
SELFTEST_N = 100_000
# kdic's shipped list of held-back image hashes (D-64d), where kdic.io.heldout reads it; without it kdic opens no image.
HELDOUT_LIST = ("kdic.io", "heldout_sha256.json")


def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    return k32


def process_age_s() -> float | None:
    """Seconds since this process was created (Windows), or None elsewhere."""
    if sys.platform != "win32":
        return None
    k32 = _kernel32()
    creation, exited, kernel, user, now = (wintypes.FILETIME() for _ in range(5))
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    if not k32.GetProcessTimes(k32.GetCurrentProcess(), ctypes.byref(creation), ctypes.byref(exited),
                               ctypes.byref(kernel), ctypes.byref(user)):
        return None
    k32.GetSystemTimePreciseAsFileTime(ctypes.byref(now))

    def ticks(ft: wintypes.FILETIME) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    return (ticks(now) - ticks(creation)) / 1e7


def loaded_modules() -> list[str]:
    """Full paths of every module (DLL, pyd, exe) loaded in this process (Windows), else []."""
    if sys.platform != "win32":
        return []
    k32 = _kernel32()
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    proc = k32.GetCurrentProcess()
    handles = (wintypes.HMODULE * 4096)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModulesEx(proc, handles, ctypes.sizeof(handles), ctypes.byref(needed), 0x03):
        return []
    buf = ctypes.create_unicode_buffer(32768)
    paths = []
    for i in range(min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(handles))):
        if psapi.GetModuleFileNameExW(proc, handles[i], buf, len(buf)):
            paths.append(buf.value)
    return sorted(paths, key=str.lower)


def file_version(path: str) -> str | None:
    """The file version ("a.b.c.d") from a DLL's version resource (Windows), or None when it has none."""
    if sys.platform != "win32":
        return None
    ver = ctypes.WinDLL("version", use_last_error=True)
    ver.GetFileVersionInfoSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
    ver.GetFileVersionInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    ver.VerQueryValueW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
                                   ctypes.POINTER(wintypes.UINT)]
    size = ver.GetFileVersionInfoSizeW(path, None)
    if not size:
        return None
    buf = ctypes.create_string_buffer(size)
    info, length = ctypes.c_void_p(), wintypes.UINT()
    if not ver.GetFileVersionInfoW(path, 0, size, buf) or \
            not ver.VerQueryValueW(buf, "\\", ctypes.byref(info), ctypes.byref(length)) or length.value < 52:
        return None
    fixed = ctypes.cast(info, ctypes.POINTER(wintypes.DWORD * 13)).contents   # VS_FIXEDFILEINFO
    ms, ls = fixed[2], fixed[3]                                                 # dwFileVersionMS, dwFileVersionLS
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}.{ls & 0xFFFF}"


def numba_environment() -> dict:
    """NUMBA_* in effect, and the user's values the frozen runtime hook did not honour (packaging/windows)."""
    def loads(name: str) -> dict:
        try:
            return json.loads(os.environ.get(name) or "{}")
        except ValueError:
            return {"unreadable": os.environ.get(name)}
    return {"in_effect": {k: v for k, v in sorted(os.environ.items()) if k.upper().startswith("NUMBA_")},
            "user": loads("KDIC_NUMBA_ENV_USER"), "dropped_by_runtime_hook": loads("KDIC_NUMBA_ENV_DROPPED")}


def numba_selftest() -> dict:
    import numba  # noqa: PLC0415

    from kdic_gui import selftest_kernel  # noqa: PLC0415
    value = selftest_kernel.weighted_sum(SELFTEST_N)
    stats = selftest_kernel.weighted_sum.stats
    return {"checksum": repr(float(value)), "layer": numba.threading_layer(),
            "cache_hits": sum(stats.cache_hits.values()), "cache_misses": sum(stats.cache_misses.values()),
            "cache_dir": numba.config.CACHE_DIR, "num_threads": numba.config.NUMBA_NUM_THREADS,
            "cpu_name": numba.config.CPU_NAME}          # "generic" in the frozen bundle (D-109d); None: this CPU's


def numpy_simd() -> dict:
    """numpy's SIMD kernels in this process (lead ruling 78 (b)): its baseline, the dispatched feature groups above it
    that run ("active") and those that do not ("not_active": absent on this CPU, or switched off by
    NPY_DISABLE_CPU_FEATURES, which the frozen bundle's runtime hook sets so that only the baseline runs), the
    variable as found, and the user's numpy CPU variables the hook dropped."""
    import numpy  # noqa: PLC0415
    simd = numpy.show_config(mode="dicts")["SIMD Extensions"]
    try:
        dropped = json.loads(os.environ.get("KDIC_NUMPY_ENV_DROPPED") or "{}")
    except ValueError:
        dropped = {"unreadable": os.environ.get("KDIC_NUMPY_ENV_DROPPED")}
    # show_config leaves out a list that is empty
    return {"baseline": list(simd.get("baseline", [])), "active": list(simd.get("found", [])),
            "not_active": list(simd.get("not found", [])),
            "disabled": os.environ.get("NPY_DISABLE_CPU_FEATURES"), "dropped_by_runtime_hook": dropped}


def opencv_cpu() -> dict:
    """OpenCV's CPU kernels in this process (lead ruling 81 (e)): its feature line, the features its build dispatches
    above the baseline, those active here (not switched off by OPENCV_CPU_DISABLE, which the frozen bundle's runtime
    hook sets, and present on this CPU), whether Intel IPP runs (OPENCV_IPP=disabled in the bundle), the variables as
    found and the user's OpenCV CPU variables the hook dropped."""
    import cv2  # noqa: PLC0415
    line = cv2.getCPUFeaturesLine().split()
    try:
        dropped = json.loads(os.environ.get("KDIC_OPENCV_ENV_DROPPED") or "{}")
    except ValueError:
        dropped = {"unreadable": os.environ.get("KDIC_OPENCV_ENV_DROPPED")}
    return {"line": " ".join(line), "dispatched": [t.lstrip("*").rstrip("?") for t in line if t.startswith("*")],
            "active": [t.lstrip("*") for t in line if t.startswith("*") and not t.endswith("?")],
            "ipp": bool(cv2.ipp.useIPP()), "disabled": os.environ.get("OPENCV_CPU_DISABLE"),
            "ipp_variable": os.environ.get("OPENCV_IPP"), "dropped_by_runtime_hook": dropped}


def heldout_list() -> dict:
    """kdic's list of held-back images read the way kdic reads it (importlib.resources): the sha256 of its bytes, the
    number of image hashes and of register entries; {"error": ...} when it cannot be read (PENDING_FIXES PKG G2)."""
    package, name = HELDOUT_LIST
    try:
        data = resources.files(package).joinpath(name).read_bytes()
        held = json.loads(data)["held_out"]
        hashes = {sha for entry in held.values() for sha in entry["sha256"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"sha256": hashlib.sha256(data).hexdigest(), "hashes": len(hashes), "entries": len(held)}


def help_first_page(root: Path | None = None) -> dict | None:
    """The page the Help tab opens first (its title, file and the sha256 of its bytes), found as the Help browser
    finds it (the package data kdic_gui/docs, else a source checkout's docs/user_manual); None when it is absent."""
    from kdic_gui.screens.help import browser  # noqa: PLC0415
    page = browser.pages(root)[0]
    if not page.path.is_file():
        return None
    return {"title": page.title, "page": browser.PAGES[0][1],
            "sha256": hashlib.sha256(page.path.read_bytes()).hexdigest()}


def judge(result: dict) -> dict:
    problems = []
    if not result.get("help_first_page"):
        problems.append("the Help tab's first page is not in this build, so Help shows no user documents "
                        "(ruling 43 (d))")
    if "error" in (result.get("heldout_list") or {}):
        problems.append(f"kdic's list of held-back images is not readable, so kdic would refuse every image: "
                        f"{result['heldout_list']['error']}")
    missing = [t for t in REQUIRED_TABS if t not in result.get("tabs", [])]
    if missing:
        problems.append(f"tabs missing: {missing}")
    if result.get("threading_layer") != "omp":
        problems.append(f"numba threading layer is {result.get('threading_layer')!r}, not 'omp' (S9g C4)")
    if not result.get("about_has_label"):
        problems.append("the About text lacks the Lab Release label")
    if result.get("numba_checksum") != EXPECTED_CHECKSUM:
        problems.append(f"self-test checksum {result.get('numba_checksum')!r} != {EXPECTED_CHECKSUM}")
    gaps = core_gaps(result.get("acquire_core") or {})
    if gaps:
        problems.append("the acquisition core is not complete in this build (T018; the Acquire tab would fall back "
                        f"to UnavailableBackend or lose a device): {'; '.join(gaps)}")
    return {"ok": not problems, "problems": problems}


def core_gaps(core: dict) -> list[str]:
    """What keeps the Acquire tab from its full acquisition core (kdic_gui.acquire_core.describe()); [] for none."""
    gaps = []
    if core.get("screens_get") != "KdicAcquireBackend":
        gaps.append(f"the screens get {core.get('screens_get')} ({core.get('missing', 'no reason given')})")
    absent = sorted(set(REQUIRED_BACKENDS) - set(core.get("backends", ())))
    if absent:
        gaps.append(f"plug-ins missing: {', '.join(absent)}")
    if core.get("problems"):
        gaps.append(f"plug-ins not loaded: {'; '.join(core['problems'])}")
    gaps += [f"{name} {core.get(name, 'missing')}" for name in ("nidaqmx", "comtypes")
             if str(core.get(name, "missing")).startswith("missing")]
    return gaps


def _window_part(t_main: float) -> tuple[dict, dict]:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication  # noqa: PLC0415

    from kdic_gui.about import qt_versions  # noqa: PLC0415
    from kdic_gui.shell.window import MainWindow  # noqa: PLC0415
    app = QApplication.instance() or QApplication(["kdic-gui", "--smoke"])
    window = MainWindow()
    window.show()
    app.processEvents()
    timing = {"process_to_window_s": process_age_s(), "python_to_window_s": time.perf_counter() - t_main}
    dialog = window.open_about()
    dialog.show()
    app.processEvents()
    seen = {"tabs": window.tab_titles(), "about_has_label": LABEL in dialog.text() and LABEL in window.windowTitle()}
    dialog.close()
    window.close()
    app.processEvents()
    qt, pyside = qt_versions()
    timing["window_closed_s"] = time.perf_counter() - t_main
    return seen, {"timing": timing, "qt_platform": app.platformName(), "qt_version": qt, "pyside6_version": pyside}


def run_smoke(t_main: float | None = None) -> dict:
    t_main = time.perf_counter() if t_main is None else t_main
    seen, info = _window_part(t_main)
    import kdic  # noqa: PLC0415
    from kdic.identity import code_identity  # noqa: PLC0415

    from kdic_gui.about import acquire_identity, gui_identity  # noqa: PLC0415
    from kdic_gui.acquire_core import describe  # noqa: PLC0415
    t_numba = time.perf_counter()
    nb = numba_selftest()
    info["timing"]["numba_selftest_s"] = time.perf_counter() - t_numba
    result = {"version": __version__, "label": LABEL, **seen, "kdic_version": kdic.__version__,
              "kdic_identity": code_identity(), "gui_identity": gui_identity(), "acquire_identity": acquire_identity(),
              "numba_checksum": nb.pop("checksum"), "threading_layer": nb.pop("layer"),
              "acquire_core": describe(), "heldout_list": heldout_list(), "help_first_page": help_first_page()}
    modules = loaded_modules()
    nb["vcomp140"] = [{"path": m, "version": file_version(m)} for m in modules
                      if os.path.basename(m).lower() == "vcomp140.dll"]
    nb["environment"] = numba_environment()
    info["timing"]["total_s"] = time.perf_counter() - t_main
    return {**judge(result), "result": result, "numba": nb, "numpy_simd": numpy_simd(), "opencv": opencv_cpu(),
            **info,
            "frozen": bool(getattr(sys, "frozen", False)),
            "executable": sys.executable, "modules": modules}
