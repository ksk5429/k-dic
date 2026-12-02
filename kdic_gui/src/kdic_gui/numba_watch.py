# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""What numba compiled during a run, and what it loaded from its cache (lead ruling 82 (d)).

The release ships a numba cache made at build, so that a user's first run loads the engine's compiled functions
instead of compiling them (SC-010: the JIT pause of a first run). `watch()` records numba's compile events around a
run (numba fires one only when it compiles, never when it loads from the cache) and, after it, counts the cache hits
of the numba functions of the given packages; `--training-check` and `--training-reference` report it as
`numba_compiles`, which the release's smoke reads: a first run must compile nothing and load something. numba is
imported only when a watch starts.
"""
from __future__ import annotations

import contextlib
import sys
from typing import Iterator

PACKAGES = ("kdic", "kdic_gui", "kdic_acquire")


def _name(dispatcher) -> str:
    func = getattr(dispatcher, "py_func", None)
    return f"{func.__module__}.{func.__qualname__}" if func is not None else repr(dispatcher)


def cache_hits(prefixes=PACKAGES) -> int:
    """Cache loads of every numba function defined at module level in the given packages, in this process."""
    from numba.core.dispatcher import Dispatcher  # noqa: PLC0415
    seen: dict[int, Dispatcher] = {}
    for name, module in list(sys.modules.items()):
        if module is None or name.split(".")[0] not in prefixes:
            continue
        for value in list(vars(module).values()):
            if isinstance(value, Dispatcher):
                seen[id(value)] = value
    return sum(sum(d.stats.cache_hits.values()) for d in seen.values())


@contextlib.contextmanager
def watch(prefixes=PACKAGES) -> Iterator[dict]:
    """Yields a dict that holds, once the block ends: `compiled` (the functions numba compiled, sorted), `compiles`
    (how many compilations) and `loaded` (cache loads of the packages' numba functions)."""
    from numba.core import event  # noqa: PLC0415
    seen: dict = {}
    with event.install_recorder("numba:compile") as recorder:
        yield seen
    starts = [ev for _time, ev in recorder.buffer if ev.is_start]
    seen.update(compiled=sorted({_name(ev.data["dispatcher"]) for ev in starts}), compiles=len(starts),
                loaded=cache_hits(prefixes))
