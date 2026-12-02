"""Frames with equal raw samples: one image more than once (spec 002 FR-009's duplicate rule; lead ruling 32 (c)).

Provenance: written by lane RAWDUP from spec 002 FR-009 and FR-023, lead ruling 32 (c) and the bench finding of
2026-10-26 in kdic_design/PENDING_FIXES.md (specification level); no third-party code.

- A frame's samples are what K-DIC analyses before any conversion: an ARW's decoded raw mosaic (`ArwImage.native`,
  the visible area the reader uses), another image's decoded pixels (`LoadedImage.native`), or an array. Two frames
  are equal when their sample type, shape and values are equal (`samples_digest`), whatever their files' metadata,
  layout, byte order or format.
- The a7 II writes one exposure several times under White Balance or DRO bracketing; the files differ, the raw
  samples do not (bench 2026-10-26, DSC00086-00106). Such frames are never separate measurements, and a static
  series of them would give a zero noise floor (D-92f; ENG-3 floors).
- `refuse_equal_samples` raises `kdic.io.images.EqualSamplesError` naming every group of equal frames, with the
  maker note's bracket mode when an ARW records one. `kdic.io.images.read_series` and
  `kdic.metrology.floors.static_floor` call it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from kdic.io.images import EqualSamplesError, LoadedImage, read_image

FIX = "Fix: keep one frame of each group, or take the images again with Drive Mode Single Shooting and bracketing off."


def samples_digest(item) -> str:
    """sha256 of a frame's samples (a LoadedImage's `native` or an array); the sample type (in native byte order)
    and the shape are hashed with the values, so equal digests mean equal samples."""
    a = item.native if isinstance(item, LoadedImage) else np.asarray(item)
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("="))
    h = hashlib.sha256(f"{a.dtype.str} {a.shape}\n".encode("ascii"))
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


@dataclass(frozen=True)
class _Frame:
    frame: int
    name: str
    path: str | None                # None for an array
    digest: str
    file_sha256: str | None         # None for an array
    arw: object | None              # kdic.io.raw_arw.ArwMetadata of an ARW frame


def _frame(k: int, item) -> _Frame:
    """One frame's digest; a path is read here and only its digest is kept (one image in memory at a time)."""
    if isinstance(item, (str, Path)):
        item = read_image(item)
    if not isinstance(item, LoadedImage):
        return _Frame(k, f"array {k}", None, samples_digest(item), None, None)
    info = item.info
    return _Frame(k, info.name, str(Path(info.path).resolve()), samples_digest(item), info.sha256,
                  getattr(info, "arw", None))


def _bracket_modes(group: Sequence[_Frame]) -> list[str]:
    return sorted({f.arw.bracket.mode_name for f in group
                   if f.arw is not None and f.arw.bracket.state == "bracketed"})


def _group_text(group: Sequence[_Frame]) -> str:
    parts = [f"{f.frame} ({f.name})" for f in group]
    names = "frames " + ", ".join(parts[:-1]) + " and " + parts[-1]
    files = {f.file_sha256 for f in group}
    if None not in files and len(files) == 1:
        if len({f.path for f in group}) == 1:
            return f"{names} are one file listed more than once"
        return f"{names} are identical files (equal sha256): one image listed more than once"
    kinds = {f.arw is not None for f in group}
    what = "raw mosaics" if kinds == {True} else "pixels" if kinds == {False} else "samples"
    differ = " although the files differ" if None not in files else ""
    modes = _bracket_modes(group)
    mode = f"; the maker note records {' and '.join(modes)}" if modes else ""
    return (f"{names} have equal raw samples (their decoded {what} are identical{differ}): a repeated or bracketed "
            f"exposure, not separate images{mode}")


def refuse_equal_samples(items: Sequence, *, context: str = "the series", note: str = "") -> None:
    """Raise EqualSamplesError naming every group of frames with equal samples. `items` are LoadedImages, image
    paths (read here, never kept) or arrays, in frame order; `note` is added after the FR-009 sentence."""
    groups: dict[str, list[_Frame]] = {}
    for k, item in enumerate(items):
        f = _frame(k, item)
        groups.setdefault(f.digest, []).append(f)
    equal = [g for g in groups.values() if len(g) > 1]
    if equal:
        raise EqualSamplesError(f"{context} cannot be analysed: {'; '.join(_group_text(g) for g in equal)}. K-DIC "
                                f"refuses a series that holds one image more than once (spec 002 FR-009){note}. "
                                f"{FIX}")
