"""The SE of the VSG study's convergence rule: the change of two peaks as one linear form of the displacements
(KR-204, KR:1715; lead ruling 51 1.9 (a); plan S8 track B, B8).

Provenance: written by the S8 track B builder from lead ruling 51 1.9 (a) (SE = sigma(w1 - w2) / |p1|, the two
strain operators' weight rows propagated by track A's stationary form), KR-080 (sigma "propagated through the linear
strain operator", KR:784) and B3's `StrainOperator` layout; no oracle or third-party code.

A peak of the cut is a bilinear sample of the strain lattice (`vsg_study.cut_profile`), each node's small strain is
its operator row applied to the displacements (exx = du/dX, eyy = dv/dY, exy = (du/dY + dv/dX) / 2), so the peak is
a linear form of u and v of its frame. |p1| - |p2| is, to first order, s1 q1 - s2 q2 (s the peaks' signs), one form
of one field when both peaks come from the same analysis; its sigma is `propagate.linear_operator_sigma`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

_ROWS = {"exx": ((0, 0, 1.0),), "eyy": ((1, 1, 1.0),), "exy": ((0, 1, 0.5), (1, 0, 0.5))}   # (u|v, d/dX|d/dY, x)


@dataclass(frozen=True, eq=False)
class PeakForm:
    """A peak as a linear form of the run's displacements, q_f = sum(w_u[f] u[f]) + sum(w_v[f] v[f]), each (F, P);
    `at` the point of the lattice node nearest the peak (where track A's form reads the local sigma)."""

    w_u: Any
    w_v: Any
    at: int = -1


def _bilinear(x, y, x0, y0, step):
    gx, gy = (x - x0) / step, (y - y0) / step
    i0, j0 = int(np.floor(gy)), int(np.floor(gx))
    ty, tx = gy - i0, gx - j0
    return [(i, j, wy * wx) for i, wy in ((i0, 1 - ty), (i0 + 1, ty)) for j, wx in ((j0, 1 - tx), (j0 + 1, tx))
            if wy * wx != 0]


def peak_form(op, result, step, frame, xy, component) -> PeakForm:
    """The small-strain `component` at xy of the 1-based `frame`, bilinear in the lattice nodes as `cut_profile`
    samples it, as a linear form of the displacements through the strain operator's rows (CD, PLS, FE_triangle)."""
    from kdic.metrology.strain import lattice_indices
    if op.offsets.shape[1] == 1:
        raise ValueError("WG strain is each point's own gradient parameters, not a linear form of the displacements")
    ix, iy, shape = lattice_indices(result.x, result.y, step)
    node = np.full(shape, -1, np.int64)
    node[iy, ix] = np.arange(ix.size)
    row = np.full(op.status.shape, -1, np.int64)
    row[op.points[:, 0], op.points[:, 1]] = np.arange(op.points.shape[0])
    w, f = np.zeros((2,) + op.status.shape), int(frame) - 1
    nodes = _bilinear(xy[0], xy[1], float(result.x.min()), float(result.y.min()), step)
    for i, j, b in nodes:
        r = row[f, node[i, j]] if node[i, j] >= 0 else -1
        if r < 0:
            raise ValueError(f"the peak at {xy} reads a lattice node without a strain value")
        nbr = op.offsets[r, :, 0]
        used = nbr >= 0
        for comp, axis, factor in _ROWS[component]:
            np.add.at(w[comp, f], nbr[used], b * factor * op.weights[r, used, axis])
    i, j, _ = max(nodes, key=lambda n: n[2])
    return PeakForm(w[0], w[1], int(node[i, j]))


def difference_sigma(result, frame, forms, signs):
    """(sigma of s1 q1 - s2 q2 at the 1-based frame, A's label) or (None, the reason): one row of track A's
    `LinearForm`, reported at the first peak's node, through `propagate.linear_operator_sigma`."""
    from kdic.metrology import propagate
    from kdic.metrology.linear_forms import LinearForm
    (a, b), (s1, s2), f = forms, signs, int(frame) - 1
    w_u, w_v = s1 * a.w_u[f] - s2 * b.w_u[f], s1 * a.w_v[f] - s2 * b.w_v[f]
    read = np.flatnonzero((w_u != 0) | (w_v != 0))
    form = LinearForm(np.array([[f, a.at]], np.int64), read[None, :].astype(np.int64),
                      np.stack([w_u[read], w_v[read]], axis=-1)[None])
    try:
        q = propagate.linear_operator_sigma(result, form)
    except NotImplementedError as exc:
        return None, f"SE not computed: {exc}"
    if q.sigma is None:
        return None, f"SE not computed: {q.reason}"
    return float(np.asarray(q.sigma, dtype=float)[f, a.at]), q.label


def se_source(entries, frame):
    """se(k1, k2) over one component's rows; entries[k] = (result, settings, peak, peak_xy, setting index,
    component)."""
    from kdic.metrology.strain_operator import strain_operator
    ops = {}

    def se(k1, k2):
        (r1, s1, p1, xy1, key1, comp), (r2, s2, p2, xy2, key2, _) = entries[k1], entries[k2]
        if r1 is not r2:
            return None, ("SE not computed: the two VSGs come from different analyses (a user grid of subsets or "
                          "steps), so their change is not one linear form of one field (lead ruling 51 1.9 (a))")
        if "WG" in (s1.qoi.strain_method.kind, s2.qoi.strain_method.kind):
            return None, "SE not computed: a WG peak is the subset's own gradient, not a form of the displacements"
        forms = []
        for s, xy, key in ((s1, xy1, key1), (s2, xy2, key2)):
            if key not in ops:
                ops[key] = strain_operator(r1, s)
            forms.append(peak_form(ops[key], r1, s.points.spacing, frame, xy, comp))
        return difference_sigma(r1, frame, forms, (float(np.sign(p1)), float(np.sign(p2))))
    return se
