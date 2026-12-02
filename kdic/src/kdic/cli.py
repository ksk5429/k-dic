"""The shipped CLI `k-dic` (alias `kdic`; KR-153): commands discovered from `kdic/commands/` (ARCH 3, 5.2).

Provenance: written from KDIC_ARCHITECTURE.md 5.2 (specification level); no third-party code.

A start that names a command imports that command's module only (STARTUP, lead ruling 72 (i)): the harness starts
one process per job, and every command module loads its own packages (the advisor scipy.signal, analyse numba and
h5py). A start whose first argument is `--version` imports none. A bare `k-dic`, `--help` and any name that is not
a command module's own command build the full parser, so they list, and the registry checks, every module as before.
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from types import ModuleType
from typing import Sequence

import kdic.commands as commands      # not `from kdic import commands`: kdic.__getattr__ would load kdic.api
from kdic.commands import REQUIRED_ATTRS, discover


def build_parser(modules: Sequence[ModuleType] | None = None) -> argparse.ArgumentParser:
    """The parser with a subparser for each of `modules` (default: every command module)."""
    from kdic import __version__  # noqa: PLC0415
    parser = argparse.ArgumentParser(prog="k-dic", description="K-DIC: 2D subset digital image correlation")
    parser.add_argument("--version", action="version", version=f"k-dic {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for mod in discover() if modules is None else modules:
        mod.add_parser(sub)
    return parser


def named_command(argv: Sequence[str]) -> ModuleType | None:
    """The command module that `argv` names first, imported alone; None when `argv` starts with an option or with a
    name that is not the command of the module of that name (`solve-points` is solve_points.py's command)."""
    if not argv or argv[0].startswith("-"):
        return None
    name = argv[0].replace("-", "_")
    if name.startswith("_") or name not in {i.name for i in pkgutil.iter_modules(commands.__path__)}:
        return None
    mod = importlib.import_module(f"{commands.__name__}.{name}")
    if not all(hasattr(mod, a) for a in REQUIRED_ATTRS) or mod.COMMAND != argv[0]:
        return None
    return mod


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--version"]:
        modules = ()                     # argparse prints the version and exits at the first argument
    else:
        one = named_command(argv)
        modules = discover() if one is None else (one,)
    parser = build_parser(modules)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    handlers = {mod.COMMAND: mod for mod in modules}
    return handlers[args.command].run(args)
