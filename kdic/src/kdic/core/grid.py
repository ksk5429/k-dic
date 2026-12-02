"""Grids and point sets of the field engine: the ROI mask, the requested points, the guide lattice (plan S7; KR-040).

Provenance: written by the S7 interface builder (step I0) from plans/S7_LAB_TRACKS.md sections 1-2 and
KDIC_ARCHITECTURE.md 4.1 (row A7) and 6.2 (specification level), bodies by the S7 track A builder; no third-party
code. A signature change is the lead's, announced by notes file (kdic/tests/test_s7_interfaces.py pins them).

Rules (S7_LAB_TRACKS 2; KR-040, KR-027):
- Requested points follow the refio.grid_points support rule: every pixel of the subset inside the image and the ROI
  (S6 `subset_inside`), row-major (y, then x), on a lattice anchored at the origin. A lattice, a line and a band drop
  the centres without support; an explicit point list is the user's, so an unsupported point is refused, never
  dropped. Non-integer point lists are refused: not in this build (plan S6.1 builds them, D-81d).
- Indices of the `grid` block: lattice x = ix * step, y = iy * step; line x = ix * spacing, iy = 0; band
  x = ix * spacing, y = row - m + iy; point list ix = the position in the list, iy = 0.
- Guide nodes lie at (i g, j g) with full subset support, g = `AnalysisSettings.guide_step` (auto = ceil(S / 2)), and
  depend on the image shape, the ROI and the subset only, never on the requested step or point set (W13). Only
  supported nodes are listed, so `material` and `valid` are all True in frame 0 (track C's moved nodes change
  `valid`). Neighbour columns are the lattice offsets in raster order: 4-neighbourhood (0, -1), (-1, 0), (+1, 0),
  (0, +1); 8-neighbourhood (-1, -1), (0, -1), (+1, -1), (-1, 0), (+1, 0), (-1, +1), (0, +1), (+1, +1) (dx, dy in
  lattice steps), -1 where that node does not exist.
- Components: two nodes are connected when they are lattice 4-neighbours; `component` numbers the connected sets
  0, 1, ... in the order of their first node. Two 4-neighbours' subsets overlap inside the ROI, so a component lies in
  one 4-connected ROI component; an ROI part reached only through a bridge narrower than a subset carries no linking
  node and is its own component, so it gets its own seed (KR-042 "disconnected ROI parts get one seed each").
- A 4-connected component of supported centres that holds no lattice position gets one node off the lattice, the
  supported centre nearest its centroid (ties: first in raster order), without neighbours, as a component of its own,
  listed after the lattice nodes in the order of the parts' first centres (lead ruling 79 (c), CF-1), so its points
  are not lost for want of a seed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

from kdic.core import compat
from kdic.core.fieldtypes import GuideNodes, UnreadableImageError, read_input
from kdic.core.subset import SubsetGeometry, edge_keep, kept_share, roi_mask, subset_inside, supported_mask
from kdic.io.images import LoadedImage, UnsupportedImageError

if TYPE_CHECKING:
    from kdic.settings import AnalysisSettings, PointSet

LATER = "not in this build"
# Unit T9-EDGE-F (lead ruling 284 (b)): the kept share a truncated LATTICE point needs (robust only). Along a straight
# edge a subset keeping share s has its kept pixels' middle S (1 - s) / 2 from the centre over an extent s S, so at
# s >= 2/3 the centre lies inside the middle half of the kept pixels; below it the value at the centre extrapolates
# the subset's fit (at 1/2 the centre is their very edge). Measured with the frame loop wired (unit notes): every
# unmarked value above SRQ8.unmarked_error_px on three robust fixtures was a point keeping 0.53-0.62; at 2/3 or more
# at most 0.085 px. Listed points keep D-166e's MIN_USABLE_SHARE (the solve masks fewer).
TRUNCATED_LATTICE_SHARE = 2.0 / 3.0
# T9-INT3's fix round (ruling 284 (b), 'a higher kept share for lattice points'): a lattice point also keeps
# (S - 2 band) / S, so its subset loses at most two bands of its width and the lattice reaches one band closer to
# the edge than KR-027's at every size (at 31 px with the 5 px band: the 2/3 rule itself). Fewer pixels and an
# off-centre fit raise a point's random error: on T9-NOISE's 40 GL white-noise fixture (73 px) the points keeping
# 0.77-0.85 took the unmarked P95 over D-167e's 0.1 px (0.1068 px); with this rule 0.083 px (AI-checked).
TRUNCATED_WIDTH_LOSS_BANDS = 2
OFFSETS = {4: ((0, -1), (-1, 0), (1, 0), (0, 1)),
           8: ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))}


def roi_mask_for(settings: AnalysisSettings, shape: tuple[int, int], roi_mask_image=None) -> np.ndarray | None:
    """The frame-0 ROI as bool (H, W) from `settings.roi` (rectangle, polygon, or mask with `roi_mask_image`),
    or None when the run has no ROI (S6 `core.subset.roi_mask`).

    roi_mask_image: a bool (H, W) array (taken as given), or a path or `kdic.io.images.LoadedImage` of the mask image,
    whose file sha256 must equal `settings.roi.sha256`; its non-zero pixels are the ROI. Crack, hole and exclusion
    masks (`settings.masks`) are refused (not in this build), never ignored.
    """
    if settings.masks:
        kinds = ", ".join(sorted({m.kind for m in settings.masks}))
        raise ValueError(f"masks ({kinds}): crack, hole and exclusion masks (KR-091 levels 2-4) are {LATER}; fix: "
                         "remove them, or draw the ROI around the region instead")
    roi = settings.roi
    if roi_mask_image is not None and (roi is None or roi.kind != "mask"):
        raise ValueError("a mask image was given but the settings' ROI is not a mask ROI (ROI.mask(sha256))")
    if roi is not None and roi.kind == "mask" and roi_mask_image is not None:
        roi_mask_image = _mask_image(roi_mask_image, roi.sha256)
    mask = roi_mask(roi, shape, roi_mask_image)
    if mask is not None and settings.compat.roi_erosion:               # track X (KR-140; OS C27)
        mask = compat.erode_roi(np.asarray(mask, dtype=bool), settings.subset.size)
    return mask


def _mask_image(obj, sha256: str) -> np.ndarray:
    """The mask image's ROI. A file that is missing or cannot be opened or decoded (a folder, no permission, empty, cut
    short) is a `fieldtypes.UnreadableImageError` (a ValueError) naming it, like a corrupt or wrong file, so every
    caller states it as an "ROI" refusal (ANALYSE review r3, R3-W1; S7 check 5, CW-5; FR-018), never an exception of
    the reader; so is a file that S5's reader refuses (UnsupportedImageError), with its own fix (S7 check 6, NW-1)."""
    if isinstance(obj, np.ndarray):
        return obj
    try:
        image = obj if isinstance(obj, LoadedImage) else read_input(obj)
    except UnsupportedImageError as exc:
        raise UnreadableImageError(obj, exc) from exc
    if image.info.sha256 != sha256:
        raise ValueError(f"the ROI mask image {image.info.name} has sha256 {image.info.sha256}, but the settings name "
                         f"{sha256}: the wrong mask file")
    return np.asarray(image.data) != 0


def requested_points(points: PointSet, shape: tuple[int, int], roi_mask: np.ndarray | None,
                     geometry: SubsetGeometry) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(xs, ys, ix, iy) of the requested points with full subset support, row-major.

    points: GPG row A7 (`lattice(step)`, `line(row, spacing)`, `band(row, m, spacing)` or an integer `points` list);
    xs, ys (P,) f8 integer-valued px; ix, iy (P,) i8 their indices (module docstring). Raises ValueError for
    non-integer point coordinates (not in this build), for a listed point without full support, or when no point has
    full support.
    """
    return truncated_points(points, shape, roi_mask, geometry, None)


def truncated_points(points: PointSet, shape: tuple[int, int], roi_mask: np.ndarray | None,
                     geometry: SubsetGeometry, band: int | None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`requested_points` with truncated support (KR-091; the robust profile's, unit T9-EDGE, band from
    `core.pair_prep.support_band`). band None, or no ROI: `requested_points` itself (KR-027). An integer band with an
    ROI: a centre has support when it has KR-027's full support (always listed: unit T9-EDGE-F), or when its subset
    lies inside the image and its centre pixel inside the ROI; a lattice,
    line or band also drops the centres whose subset keeps fewer than `lattice_share(geometry, band)` (2/3, and
    (S - 2 band) / S; units T9-EDGE-F and T9-INT3) of its pixels on `subset.edge_keep(roi_mask, band)`, while a
    listed point stays listed (the solve masks one that keeps fewer than D-166e's `pixel_mask.MIN_USABLE_SHARE`,
    `screen.prescreen`)."""
    h, w = int(shape[0]), int(shape[1])
    if points.kind == "points":
        return _point_list(points.coords, (h, w), roi_mask, geometry, band)
    sp = int(points.spacing)
    cols = np.arange(0, w, sp, dtype=np.int64)
    if points.kind == "lattice":
        rows = np.arange(0, h, sp, dtype=np.int64)
        first = 0
    else:
        m = int(points.m) if points.kind == "band" else 0
        first = int(points.row) - m
        rows = np.arange(max(first, 0), min(int(points.row) + m, h - 1) + 1, dtype=np.int64)
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    xs, ys = xx.ravel(), yy.ravel()
    keep = _supported(geometry, xs.astype(np.float64), ys.astype(np.float64), (h, w), roi_mask, band)
    xs, ys = xs[keep], ys[keep]
    if xs.size == 0:
        raise ValueError(f"no point of the {points.kind} has full subset support (S = {geometry.size}) in the "
                         f"{h} x {w} image and the ROI (KR-027); the largest usable subset is "
                         f"{largest_subset((h, w), roi_mask)} px")
    ix = xs // sp
    iy = ys // sp if points.kind == "lattice" else (ys - first if points.kind == "band" else np.zeros_like(ys))
    return xs.astype(np.float64), ys.astype(np.float64), ix.astype(np.int64), iy.astype(np.int64)


def _supported(geometry, xs, ys, shape, roi_mask, band, *, listed: bool = False) -> np.ndarray:
    """bool per centre: KR-027's full support (`subset_inside`) without a band or an ROI; else truncated support
    (`requested_points`, band): full support, or the subset inside the image, the centre pixel inside the ROI and,
    unless `listed`, at least `lattice_share` of the subset's pixels on `edge_keep(roi_mask, band)`. A
    full-support centre is never dropped for the band (a small ROI: the strict lattice's points stay; the solve still
    masks one keeping under D-166e's half, `screen.prescreen`)."""
    if band is None or roi_mask is None:
        return subset_inside(geometry, xs, ys, shape, roi_mask)
    roi = np.asarray(roi_mask, dtype=bool)
    full = subset_inside(geometry, xs, ys, shape, roi)          # T9-EDGE-F: KR-027's points always stay listed
    ok = subset_inside(geometry, xs, ys, shape)
    idx = np.flatnonzero(ok)
    ok[idx] = roi[ys[idx].astype(np.int64), xs[idx].astype(np.int64)]
    if not listed:
        idx = np.flatnonzero(ok & ~full)
        share = kept_share(geometry, xs[idx], ys[idx], shape, edge_keep(roi, band))
        ok[idx] = share >= lattice_share(geometry, band)            # T9-EDGE-F, T9-INT3 (ruling 284 (b)); was 1/2
    return ok | full


def lattice_share(geometry: SubsetGeometry, band: int) -> float:
    """The kept share a truncated lattice, line or band point needs (robust only): TRUNCATED_LATTICE_SHARE and
    (S - TRUNCATED_WIDTH_LOSS_BANDS band) / S, whichever is larger (S the subset size)."""
    size = int(geometry.size)
    return max(TRUNCATED_LATTICE_SHARE, (size - TRUNCATED_WIDTH_LOSS_BANDS * int(band)) / size)


def _point_list(coords, shape, roi_mask, geometry, band=None):
    p = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] == 0:
        raise ValueError("no point: the point list is empty")
    if not (np.all(np.isfinite(p)) and np.all(p == np.floor(p))):
        bad = p[~np.all(np.isfinite(p) & (p == np.floor(p)), axis=1)][0]
        raise ValueError(f"non-integer point ({bad[0]!r}, {bad[1]!r}): sub-pixel point lists are {LATER}; fix: "
                         "give integer pixel centres")
    xs, ys = np.ascontiguousarray(p[:, 0]), np.ascontiguousarray(p[:, 1])
    ok = _supported(geometry, xs, ys, shape, roi_mask, band, listed=True)
    if not ok.all():
        k = int(np.flatnonzero(~ok)[0])
        raise ValueError(f"point ({int(xs[k])}, {int(ys[k])}) has no full subset support (S = {geometry.size}) in the "
                         f"image and the ROI (KR-027); {int((~ok).sum())} of {ok.size} listed points lack it")
    n = xs.size
    return xs, ys, np.arange(n, dtype=np.int64), np.zeros(n, dtype=np.int64)


def guide_nodes(shape: tuple[int, int], roi_mask: np.ndarray | None, geometry: SubsetGeometry, g: int,
                neighbourhood: int) -> GuideNodes:
    """The frame-0 guide lattice: nodes at (i g, j g) with full subset support in the image and the ROI, row-major,
    their 4- or 8-neighbours (`Propagation.neighbourhood`) and their components (module docstring; KR-042: one seed
    per component). Independent of the requested points (W13)."""
    if neighbourhood not in OFFSETS:
        raise ValueError(f"neighbourhood must be 4 or 8, got {neighbourhood!r}")
    if isinstance(g, bool) or not isinstance(g, (int, np.integer)) or g < 1:
        raise ValueError(f"the guide step must be a positive integer, got {g!r}")
    h, w = int(shape[0]), int(shape[1])
    rows, cols = np.arange(0, h, g, dtype=np.int64), np.arange(0, w, g, dtype=np.int64)
    yy, xx = np.meshgrid(rows, cols, indexing="ij")
    ok = subset_inside(geometry, xx.ravel().astype(np.float64), yy.ravel().astype(np.float64), (h, w), roi_mask)
    ok = ok.reshape(yy.shape)
    index = np.full(yy.shape, -1, dtype=np.int64)
    index[ok] = np.arange(int(ok.sum()), dtype=np.int64)
    ny, nx = ok.shape
    jj, ii = np.nonzero(ok)                                  # lattice row, column of each node (row-major)
    nbr = np.full((jj.size, neighbourhood), -1, dtype=np.int64)
    for col, (dx, dy) in enumerate(OFFSETS[neighbourhood]):
        r, c = jj + dy, ii + dx
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        nbr[inside, col] = index[r[inside], c[inside]]
    labels, _ = ndimage.label(ok)                            # 4-connectivity on the lattice (the default structure)
    component = _first_seen_order(labels[ok])
    xs, ys = xx[ok], yy[ok]
    px, py = _nodes_of_unnoded_parts((h, w), roi_mask, geometry, xs, ys)
    if px.size:
        first = int(component.max()) + 1 if component.size else 0
        xs, ys = np.concatenate((xs, px)), np.concatenate((ys, py))
        nbr = np.concatenate((nbr, np.full((px.size, neighbourhood), -1, dtype=np.int64)))
        component = np.concatenate((component, np.arange(first, first + px.size, dtype=component.dtype)))
    n = xs.size
    return GuideNodes(xs, ys, nbr, np.ones(n, bool), component, np.ones(n, bool))


def _nodes_of_unnoded_parts(shape: tuple[int, int], mask: np.ndarray | None, geometry: SubsetGeometry,
                            xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One node for each component of supported centres without a lattice node (module docstring; CF-1)."""
    empty = np.zeros(0, dtype=np.int64)
    if mask is None and xs.size:
        return empty, empty                                  # one rectangle of centres, which holds a node
    labels, count = ndimage.label(supported_mask(geometry, shape, mask))
    noded = np.zeros(count + 1, dtype=bool)
    noded[labels[ys, xs]] = True
    boxes = ndimage.find_objects(labels)
    out_x, out_y = [], []
    for lab in np.flatnonzero(~noded[1:]) + 1:
        box = boxes[lab - 1]
        rows, cols = np.nonzero(labels[box] == lab)
        rows, cols = rows + box[0].start, cols + box[1].start
        k = int(np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2))   # first of a tie: raster order
        out_x.append(cols[k])
        out_y.append(rows[k])
    return np.array(out_x, dtype=np.int64), np.array(out_y, dtype=np.int64)


def _first_seen_order(labels: np.ndarray) -> np.ndarray:
    """Relabel 1.. labels as 0.. in the order of their first occurrence (row-major node order)."""
    if labels.size == 0:
        return labels.astype(np.int64)
    _, first = np.unique(labels, return_index=True)
    rank = np.empty(first.size, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(first.size)
    lookup = np.full(int(labels.max()) + 1, -1, dtype=np.int64)
    lookup[np.unique(labels)] = rank
    return lookup[labels]


def largest_subset(shape: tuple[int, int], roi_mask: np.ndarray | None) -> int:
    """The largest odd square subset size with at least one fully supported centre in the image and the ROI (0 when
    none), for the refusal "ROI too small for one subset" (spec 002 Story 2 scenario 3)."""
    h, w = int(shape[0]), int(shape[1])
    inside = np.ones((h, w), dtype=bool) if roi_mask is None else np.asarray(roi_mask, dtype=bool)
    if inside.shape != (h, w):
        raise ValueError(f"the ROI mask must have the image shape {(h, w)}, got {inside.shape}")
    if not inside.any():
        return 0
    padded = np.zeros((h + 2, w + 2), dtype=bool)            # the image border counts as outside
    padded[1:-1, 1:-1] = inside
    d = ndimage.distance_transform_cdt(padded, metric="chessboard")
    return int(2 * d.max() - 1)                              # a centre at chessboard distance d holds 2 d - 1
