"""Screen registry: every module (or package) in `kdic_gui.screens` is one tab of the kdic-gui.exe window.

A screen module declares `TITLE` (the tab text), `ORDER` (an int; tabs sort by ORDER, then module name) and
`create(context) -> QWidget`. Modules are found with `pkgutil.iter_modules`, so a lane adds or replaces a screen
module and never edits the shell (the plan's Registries rule, as in `kdic.commands`). Names starting with "_" are
skipped. A module without the attributes, a non-integer ORDER or two screens with one TITLE fail at start.
Qt-free: screens import Qt themselves, inside `create`.
"""
from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType

REQUIRED_ATTRS = ("TITLE", "ORDER", "create")
DEFAULT_PACKAGE = "kdic_gui.screens"


class ScreenError(RuntimeError):
    """A screen module is malformed, or two screens declare the same title."""


def discover(package: str = DEFAULT_PACKAGE) -> tuple[ModuleType, ...]:
    pkg = importlib.import_module(package)
    modules = []
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{package}.{info.name}")
        missing = [a for a in REQUIRED_ATTRS if not hasattr(mod, a)]
        if missing:
            raise ScreenError(f"screen module {mod.__name__} lacks {missing} (needs {list(REQUIRED_ATTRS)})")
        if type(mod.ORDER) is not int:
            raise ScreenError(f"screen module {mod.__name__}: ORDER must be an int, found {mod.ORDER!r}")
        modules.append(mod)
    titles: dict[str, str] = {}
    for mod in modules:
        if mod.TITLE in titles:
            raise ScreenError(f"screen title {mod.TITLE!r} is declared by {titles[mod.TITLE]} and {mod.__name__}")
        titles[mod.TITLE] = mod.__name__
    return tuple(sorted(modules, key=lambda m: (m.ORDER, m.__name__)))
