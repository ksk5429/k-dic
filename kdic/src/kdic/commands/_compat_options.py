"""The `k-dic analyse` options of OpteCAL compatibility (KR-140): `--compat optecal-1.0.8` and a repeatable
`--compat-switch NAME` (plan S7b section 1, the analyse synopsis; section 2, I0 item 4; track X, commit X0).

Provenance: written by the S7b X author (commit X0) from KDIC_REQUIREMENTS.md KR-140 and plans/S7B_TRACKS.md sections
1-2 and track X, at specification level; no OpteCAL source or output, no third-party code. A leading underscore, so
`commands.discover()` skips it; `commands/_analyse_options.py` calls it (`add`, `settings_from`). Owner: the X author.

`--compat` sets the profile (`core.compat.profile_settings`), `--compat-switch` one switch of `core.compat.SWITCHES`
(`core.compat.with_switches`); the two exclude each other. Without either the settings are unchanged. Every switch and
the profile run (track X1, X2); a refused combination is stated before the run (`core.compat.scope_refusals`).
"""
from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from kdic.core import compat

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings


def add(parser: argparse.ArgumentParser) -> None:
    """Add `--compat` and `--compat-switch` to the `k-dic analyse` parser."""
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--compat", choices=(compat.COMPAT_PROFILE,),
                   help="the OpteCAL 1.0.8 compatibility profile: every KR-140 switch on")
    g.add_argument("--compat-switch", action="append", choices=compat.SWITCHES, metavar="NAME",
                   help=f"one OpteCAL compatibility switch (KR-140), repeatable: {', '.join(compat.SWITCHES)}")


def settings_from(args, settings: AnalysisSettings) -> AnalysisSettings:
    """`settings` under the profile or with the named switches on; `settings` itself without either option."""
    if args.compat is not None:
        return compat.profile_settings(settings)
    return compat.with_switches(settings, args.compat_switch or ())
