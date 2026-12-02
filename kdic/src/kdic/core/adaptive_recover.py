"""Adaptive subsets in the recovering frame loop: unit RQ5's per-frame record under unit RQ3's retries and
re-acquisitions (TRAIN8 integration, unit RQ-MERGE2; D-166e).

Provenance: written by the RQ-MERGE2 integrator from the two units' own notes (RQ5: "the finish() call belongs right
after every dense.solve_dense ... solves RQ3's recover.py makes through solver.solve already take the ladder, but
their points get no ADAPTED_SUBSET flag or size unless finish() sees their solution"; RQ3: `core.recover` rules (2)
and (3)); it calls `core.adaptive_subset` and changes neither unit's functions; no third-party code.

Two facts made the two units' hooks meet in `core.frame_loop`:
- since RQ3 a frame may be solved more than once (rule (2): again against the last good frame, then frame 0), and
  only one attempt is kept. `finish` therefore returns the attempt's adaptive item instead of appending it to a
  run-wide list; the frame loop carries it in the attempt's items (key ITEM), so the kept attempt keeps its own and
  the run's block has exactly one item per frame;
- rule (3) re-acquires lost points against frame 0 through the pair (0, f)'s solver. With adaptive subsets that
  solver takes the ladder of sizes, but the dense solve's item knows nothing of those points. `Solver0` wraps the
  frame loop's solver factory, and its `finish` writes, at the points the re-acquisition brought back, the subset
  size the pair's solver recorded at their centres (`AdaptivePairSolver.sizes_of`: the first accepted attempt's) and
  flag ADAPTED_SUBSET where it exceeds the settings' size. Such a point passed its size's own acceptance, so it is
  never a kept low-quality point (kept False, no sigma factor).
- RQ2's saturation rule (`pixel_mask.judge`: MASKED below half usable pixels, flag SATURATED and the share where the
  subset holds a saturated or left-out pixel) is a statement about the subset that was correlated. `judge` applies it
  to each point on the subset size that solved it (`AdaptivePairSolver.sizes_of`), so an adapted point whose larger
  subset holds left-out pixels outside the settings' footprint carries its flag and share, and a point is MASKED on
  the pixels its own subset lost. `core.frame_hooks._masks` and `core.recover._judged` call it for the dense points;
  guide nodes are judged on the settings' subset as before (their size is not recorded).
With `Subset.adaptive` unset every function here returns what it was given (the item is None; `judge` is one call of
`pixel_mask.judge` with the solver's geometry, as before), so a run without the option is the run it was.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np

from kdic.core import adaptive_subset, pixel_mask
from kdic.status import Flag

ITEM = "adaptive_subset"          # the key of a frame's adaptive item in the frame loop's per-frame items


def judge(solver, b, maps, clips) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(masked, flagged, share) of `pixel_mask.judge` at the batch's points, each on the subset that solved it: the
    solver's own geometry for a plain solver and for every point at the settings' size, the larger size's geometry
    for a point an `AdaptivePairSolver` reports at that size."""
    solver = adaptive_subset.unwrap(solver)                    # a view of the pair's solver (MERGE3A)
    warp = (b.params, solver.basis)
    out = pixel_mask.judge(b.xs, b.ys, solver.geometry, maps, clips, warp)
    if not isinstance(solver, adaptive_subset.AdaptivePairSolver):
        return out
    size = solver.sizes_of(b)
    masked, flagged, share = (np.array(a, copy=True) for a in out)
    for rung in solver._rungs:
        at = np.flatnonzero(size == rung.geometry.size)
        if at.size:
            masked[at], flagged[at], share[at] = pixel_mask.judge(b.xs[at], b.ys[at], rung.geometry, maps, clips,
                                                                  (b.params[at], solver.basis))
    return masked, flagged, share


def finish(solver, sol, idx, n_points: int):
    """(sol, item): `adaptive_subset.finish` for one dense solve, its item returned (None for a plain solver)."""
    got: list = []
    sol = adaptive_subset.finish(solver, sol, idx, n_points, got)
    return sol, got[0]


class Solver0:
    """The frame loop's factory of the pair (0, f)'s solver, as `core.recover.frame` calls it, remembering the solver
    it made and the points alive before the re-acquisition (`alive`, (P,) bool)."""

    def __init__(self, make, alive) -> None:
        self._make, self._before, self.solver = make, np.array(alive, dtype=bool, copy=True), None

    def __call__(self):
        self.solver = self._make()
        return self.solver

    def finish(self, sol, items: dict, alive, xs, ys):
        """(sol, items) after `recover.frame`: the points alive now and not before the re-acquisition get their
        subset size in the frame's adaptive item and flag ADAPTED_SUBSET above the settings' size. Unchanged when
        the frame has no adaptive item, no solver was made or no point came back."""
        item = items.get(ITEM)
        back = np.flatnonzero(np.asarray(alive, dtype=bool) & ~self._before)
        solver = adaptive_subset.unwrap(self.solver)            # frame 0's pair may be a view of it (MERGE3A)
        if item is None or back.size == 0 or not isinstance(solver, adaptive_subset.AdaptivePairSolver):
            return sol, items
        at = SimpleNamespace(xs=np.asarray(xs)[back], ys=np.asarray(ys)[back],
                             exit_reason=np.asarray(sol.batch.exit_reason)[back])
        used = self.solver.sizes_of(at)
        size, kept, factor = (np.array(item[name], copy=True) for name in ("size", "kept", "factor"))
        size[back], kept[back], factor[back] = used, False, np.nan
        flags = np.array(sol.flags, dtype=np.uint16, copy=True)
        flags[back[used > self.solver.geometry.size]] |= np.uint16(Flag.ADAPTED_SUBSET)
        return (dataclasses.replace(sol, flags=flags),
                {**items, ITEM: {**item, "size": size, "kept": kept, "factor": factor}})
