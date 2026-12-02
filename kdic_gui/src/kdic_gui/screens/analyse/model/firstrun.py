# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""Whether the engine's next run compiles its kernels first (lead ruling 96 (a), (c); GUI-FIRSTRUN).

The first analysis after an install compiles 46 numba dispatchers, 37.5-43 s on the lab PC, all on the engine worker:
the window keeps responding, but without a word the member waits about 40 s longer in the check stage. A run pulls
them all in through five top-level dispatchers (`TOP_LEVEL`; a warm run loads exactly these five from the cache).
`first_run_compiles()` asks numba, on the engine worker, whether each has an overload in this process or an entry in
its cache for this build and this PC (numba's own index key: the signature, the code generator's magic tuple and the
function's bytecode hash). Missing in one: the run compiles first, and step 4 says so (`PREPARING`).

It reads numba's cache index through numba's own objects (`Dispatcher._cache`, `Cache._index_key`,
`IndexDataCacheFile._load_index`; numba is pinned in the lock), so the frozen build's cache locator and folder are the
ones read. What cannot be read is "not known" (None), and nothing is said then.
"""
from __future__ import annotations

import importlib

# the engine's top-level dispatchers of an analysis (GUI-FIRSTRUN log, section (1): bspline._evaluate,
# basis.nb_shape_table, icgn._icgn_chunks and uncertainty._warped_values in the check stage, _covariance_chunks in the
# analyse stage; every other kdic dispatcher of a run compiles nested inside one of them)
TOP_LEVEL = (("kdic.image.bspline", "_evaluate"), ("kdic.core.basis", "nb_shape_table"),
             ("kdic.core.icgn", "_icgn_chunks"), ("kdic.metrology.uncertainty", "_warped_values"),
             ("kdic.metrology.uncertainty", "_covariance_chunks"))

PREPARING = "Preparing the engine (first run after install, about a minute)"
PREPARING_NOTE = (f"{PREPARING}: K-DIC compiles its numerical kernels for this PC once, during this run's check and "
                  "analysis; the window stays usable, and later runs start at once.")


def dispatchers(top_level=TOP_LEVEL) -> list:
    return [getattr(importlib.import_module(module), name) for module, name in top_level]


def has_entry(dispatcher) -> bool:
    """True when `dispatcher` has a compiled overload in this process, or an entry in its numba cache that this
    process would load (same code generator and the same bytecode); raises AttributeError when it has no cache."""
    if getattr(dispatcher, "overloads", None):
        return True
    cache = dispatcher._cache
    tail = cache._index_key(None, dispatcher.targetctx.codegen())[1:]
    return any(key[1:] == tail for key in cache._cache_file._load_index())


def first_run_compiles(top_level=TOP_LEVEL) -> bool | None:
    """True when a top-level dispatcher has neither an overload nor a cache entry (the run compiles first), False when
    every one has, None when that cannot be read."""
    try:
        return not all(has_entry(d) for d in dispatchers(top_level))
    except Exception:  # noqa: BLE001 - not known: nothing is said, the run goes as before
        return None
