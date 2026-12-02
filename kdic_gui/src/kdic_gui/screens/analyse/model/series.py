# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The image series (data-model §2) over `kdic.open_series`: frames at native values, order, reference, mode.

The engine refuses what cannot be analysed, naming the file (FR-009, FR-013, FR-011): different sizes, unconfirmed
mixed bit depths, colour or lossy images, a file listed twice, a held-back test image, an ARW without the reader. The
GUI adds only its own two checks: a folder with no image, and a record opened as a plain folder; a folder it cannot
list is refused as a read of the images.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kdic_gui.screens.analyse.backend import EngineUnavailable
from kdic_gui.screens.analyse.model import refusals as R
from kdic_gui.screens.analyse.model.project import IMAGE_SUFFIXES, is_record
from kdic_gui.screens.analyse.model.runspec import MODES, analysis_order

MIXED_LABEL = "mixed bit depths confirmed by the member"


class SeriesOpenRefused(Exception):
    def __init__(self, refusals) -> None:
        self.refusals = list(refusals)
        super().__init__(R.render(self.refusals))


def list_images(folder) -> list[Path]:
    folder = Path(folder)
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
                  key=lambda p: p.name.lower())


@dataclass
class Series:
    info: object                       # the engine's SeriesInfo
    origin: str                        # "folder" or "record"
    folder: Path
    order: list[int] = field(default_factory=list)
    reference: int = 0
    mode: str = "single"
    record: object = None              # model.record.RecordOpen for a record
    left_out: set[int] = field(default_factory=set)    # frames the member leaves out of the analysis (ruling 61 (b))
    near_white: tuple = ()             # per image its bright pixels (model.glare.counts, made as the images are read)

    def __post_init__(self) -> None:
        if not self.order:
            self.order = list(range(len(self.frames)))

    @property
    def frames(self) -> tuple:
        return tuple(self.info.frames)

    @property
    def mixed_depth_confirmed(self) -> bool:
        return bool(getattr(self.info, "mixed_depth_confirmed", False))

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.frames[0].shape)

    def frame_array(self, index: int) -> np.ndarray:
        """Frame `index` (in file order) as the engine read it: native values, never stretched (FR-007). The facade's
        `SeriesInfo.series` is an S5 ImageSeries: its frames are `images[i].data` (lead ruling 60 (a), CW-3)."""
        return np.asarray(self.info.series.images[index].data)

    def table_rows(self) -> list[tuple[str, str, str, str]]:
        rows = []
        for f in self.frames:
            h, w = f.shape
            depth = f"{f.bits_per_sample}-bit ({f.value_bits} of {f.bits_per_sample} bits used), {f.dtype}"
            rows.append((f.name, f"{w} x {h} px", depth, f.sha256))
        return rows

    def move(self, position: int, delta: int) -> None:
        j = position + delta
        if 0 <= position < len(self.order) and 0 <= j < len(self.order):
            self.order[position], self.order[j] = self.order[j], self.order[position]

    def set_reference(self, index: int) -> None:
        if not 0 <= index < len(self.frames):
            raise ValueError(f"frame {index} is not in the series of {len(self.frames)} images")
        self.reference = index
        self.left_out.discard(index)        # the reference is always analysed

    def leave_out(self, index: int) -> None:
        """Leave frame `index` (file order) out of the analysis; the run then sends only the other images' paths
        (`kdic.check_run` and `kdic.run_analysis` take a list of paths). The reference stays, and so do two images."""
        if not 0 <= index < len(self.frames):
            raise ValueError(f"frame {index} is not in the series of {len(self.frames)} images")
        if index == self.reference:
            raise ValueError(f"{self.frames[index].name} is the reference image, which every run analyses; choose "
                             "another reference first")
        if index not in self.left_out and len(self.used_order()) <= 2:
            raise ValueError("a run needs two images: the reference and at least one other")
        self.left_out.add(index)

    def put_back(self, index: int) -> None:
        self.left_out.discard(index)

    def used_order(self) -> list[int]:
        """The member's order without the frames left out."""
        return [i for i in self.order if i not in self.left_out]

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"reference mode {mode!r} is not in Lab Release 1.0 (single or incremental)")
        self.mode = mode

    def analysis_order(self) -> tuple[int, ...]:
        return analysis_order(self.used_order(), self.reference)

    def reference_frame(self):
        return self.frames[self.reference]

    def labels(self) -> tuple[str, ...]:
        out = list(self.record.labels) if self.record is not None else []
        if self.mixed_depth_confirmed:
            out.append(MIXED_LABEL)
        return tuple(out)


def call_open_series(engine, paths, *, allow_mixed_depth: bool):
    try:
        return engine.open_series([str(p) for p in paths], allow_mixed_depth=allow_mixed_depth)
    except EngineUnavailable as exc:
        raise SeriesOpenRefused([R.unavailable(exc)]) from None
    except engine.exception("SeriesRefused") as exc:
        raise SeriesOpenRefused(R.from_exception(exc)) from None
    except (ValueError, OSError) as exc:
        raise SeriesOpenRefused(R.from_exception(exc)) from None


def open_folder(engine, folder, *, allow_mixed_depth: bool = False) -> Series:
    folder = Path(folder)
    try:
        if is_record(folder):
            raise SeriesOpenRefused([R.own("an acquisition record is opened as a record, so that its checksums are "
                                           "checked first (FR-010)", f"{folder.name} is a record.",
                                           "Use Open record for this folder.", "Open the record.", folder.name)])
        paths = list_images(folder)
    except OSError as exc:                  # its listing denied: a read of the images (review round 4 N14)
        raise SeriesOpenRefused([R.not_read(exc, "the image folder", folder.name)]) from None
    if not paths:
        raise SeriesOpenRefused([R.own("a series needs at least two images", f"{folder} holds no image file "
                                       f"({', '.join(IMAGE_SUFFIXES)}).", "Choose the folder that holds the images.",
                                       "Open another folder.", folder.name)])
    info = call_open_series(engine, paths, allow_mixed_depth=allow_mixed_depth)
    return Series(info, "folder", folder)
