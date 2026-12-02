"""Command registry: every `commands/<feature>.py` declares one CLI command and its public API names.

Provenance: written from KDIC_ARCHITECTURE.md 3 (plan review W12); no third-party code.

Modules are discovered with `pkgutil.iter_modules` in sorted order, so feature steps only add files and never
edit a shared registry. A duplicate command or API name, or a module without the required attributes, fails.
"""
from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType

REQUIRED_ATTRS = ("COMMAND", "API", "HELP", "add_parser", "run")


class RegistryError(RuntimeError):
    """A command module is malformed, or two modules declare the same command or API name."""


def discover(package: str = __name__) -> tuple[ModuleType, ...]:
    pkg = importlib.import_module(package)
    modules = []
    for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda i: i.name):
        if info.name.startswith("_"):
            continue
        mod = importlib.import_module(f"{package}.{info.name}")
        missing = [a for a in REQUIRED_ATTRS if not hasattr(mod, a)]
        if missing:
            raise RegistryError(f"command module {mod.__name__} lacks {missing} (needs {list(REQUIRED_ATTRS)})")
        modules.append(mod)
    commands: dict[str, str] = {}
    api: dict[str, str] = {}
    for mod in modules:
        if mod.COMMAND in commands:
            raise RegistryError(f"command {mod.COMMAND!r} is declared by {commands[mod.COMMAND]} and {mod.__name__}")
        commands[mod.COMMAND] = mod.__name__
        for name in mod.API:
            if name in api:
                raise RegistryError(f"API name {name!r} is declared by {api[name]} and {mod.__name__}")
            api[name] = mod.__name__
    return tuple(modules)
