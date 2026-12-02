"""``kdic-acquire root show`` and ``kdic-acquire root set <absolute folder>`` (D-105b, FR-033): this PC's lab records
folder. ``root set`` is the only writer of the machine-level setting file (``roots.setting_file()``); it refuses a
folder that the rules refuse (R-ROOT) and then writes nothing. ``root show`` prints the folder in effect, where it
comes from, and whether a lab-hardware record may be written there now.

``show_lines`` and ``root_set`` are that code for both routes: the console command prints their lines, and the
window's Lab records folder line and its Set lab records folder button (Acquire tab) show the same lines and
refusals, so an installed copy without the console command sets and shows its folder too (ROOTS round 3)."""
from __future__ import annotations

import argparse
import json

from .cli_out import _print
from .refusal import Refusal
from .rootroute import for_this_install
from .roots import RootPolicy, setting_file, set_lab_root

SET_LINE = "set it with: kdic-acquire root set <absolute folder>   (for example C:\\K-DIC_records)"


def show_lines(policy: RootPolicy) -> tuple[list[str], bool]:
    """``root show``'s lines and whether a lab-hardware record may be written under the folder now; each line names
    the route of this install (the setting's source names `root set`)."""
    try:
        root, problem = policy.resolve("lab", None, "physical"), None
    except Refusal as r:
        root, problem = None, r
    f = setting_file()
    if policy.raw_data_root is None:
        lines = [f"lab records folder: none on this PC ({policy.root_source})"]
    else:
        lines = [f"lab records folder: {policy.raw_data_root}", f"  from: {policy.root_source}"]
    lines += [f"  setting file: {f if f is not None else 'none (PROGRAMDATA is not set)'}",
              f"  training folder: {policy.training_root}"]
    if problem is None:
        lines.append(f"  lab-hardware records are written under {root}")
    else:
        lines += [f"  REFUSED {problem.rule_id}: {problem.cause} Fix: {problem.fix} Next: {problem.next}",
                  f"  {SET_LINE}"]
    return [for_this_install(line) for line in lines], problem is None


def root_set(folder: str, policy: RootPolicy) -> tuple[list[str], RootPolicy]:
    """``root set``: check ``folder`` by every rule and keep it (R-ROOT otherwise, nothing written). Returns the lines
    to show and the policy that reads the new setting, as ``root show`` now does."""
    root, f = set_lab_root(folder, policy)
    lines = [f"lab records folder set: {root}",
             for_this_install(f"  written to {f}; `kdic-acquire root show` prints it")]
    return lines, policy.reread()


def _show(policy: RootPolicy, as_json: bool) -> int:
    if as_json:
        problem = None
        try:
            policy.resolve("lab", None, "physical")
        except Refusal as r:
            problem = r
        f = setting_file()
        _print(json.dumps({"lab_records_root": None if policy.raw_data_root is None else str(policy.raw_data_root),
                           "source": policy.root_source, "setting_file": None if f is None else str(f),
                           "training_root": str(policy.training_root), "usable": problem is None,
                           "refusal": None if problem is None else problem.to_dict()}, indent=2))
        return 0 if problem is None else 1
    lines, usable = show_lines(policy)
    for line in lines:
        _print(line)
    return 0 if usable else 1


def cmd_root(a: argparse.Namespace) -> int:
    policy = getattr(a, "root_policy", None) or RootPolicy.default()
    if a.root_cmd == "show":
        return _show(policy, a.json)
    lines, _policy = root_set(a.folder, policy)  # a refusal reaches cli.main, which prints its four texts
    for line in lines:
        _print(line)
    return 0
