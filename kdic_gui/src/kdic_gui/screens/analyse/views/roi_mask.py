# Copyright (c) 2026 Kyeong-Sun Kim. SPDX-License-Identifier: BSD-3-Clause
"""The mask image of an ROI with holes (RQ7a item 3; FR-014, D-166).

The engine takes no hole mask in this build (`settings.masks` is refused), but it takes a mask ROI: an image whose
non-zero pixels are the region, named in the settings by the sha256 of its file (`kdic.ROI.mask`). An ROI with holes
therefore runs as that: the region without its holes, rasterised by `model.roi.mask_of` (pixel centres, even-odd
rule), is encoded once as an 8-bit grey PNG (0 outside, 255 inside), and the file goes into the project
(`masks/roi_<first 16 hex of its sha256>.png`) by the engine worker when a run starts. The run's record then names
the file and its sha256 (run_info.json), so "Re-create this run" finds it again.

`MaskCache` keeps the last mask made, so that the previews, the settings check and the Run press of one ROI encode
it once (the Run press itself touches no file and rasterises nothing).
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice
from PySide6.QtGui import QImage

from kdic_gui.screens.analyse.model.roi import mask_of

FOLDER = "masks"


@dataclass(frozen=True, eq=False)
class RoiMask:
    array: np.ndarray           # bool (H, W), read-only: True inside the region, False in a hole or outside
    png: bytes                  # the mask image file's bytes
    sha256: str                 # of `png`: what the settings' mask ROI names

    @property
    def file_name(self) -> str:
        return f"roi_{self.sha256[:16]}.png"

    def path_in(self, project_root) -> Path:
        return Path(project_root) / FOLDER / self.file_name

    def write(self, project_root) -> Path:
        """The mask image in the project's masks folder (on the engine worker); a file already there with these
        bytes is left as it is. Written whole or not at all (a temporary file, then a rename)."""
        path = self.path_in(project_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.is_file() and path.read_bytes() == self.png):
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_bytes(self.png)
            os.replace(tmp, path)
        return path


def png_bytes(mask: np.ndarray) -> bytes:
    """An 8-bit grey PNG of a bool image: 0 where False, 255 where True."""
    grey = np.ascontiguousarray(np.where(mask, 255, 0).astype(np.uint8))
    h, w = grey.shape
    image = QImage(grey.data, w, h, w, QImage.Format.Format_Grayscale8)
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise ValueError(f"the ROI mask image ({w} x {h} px) could not be encoded as PNG")
    return bytes(buffer.data())


def build(roi, shape) -> RoiMask:
    array = np.ascontiguousarray(mask_of(roi, tuple(shape)))
    array.setflags(write=False)
    png = png_bytes(array)
    return RoiMask(array, png, hashlib.sha256(png).hexdigest())


class MaskCache:
    """The mask of the session's ROI: None for an ROI without holes, else its `RoiMask`, made once per ROI and
    image shape."""

    def __init__(self) -> None:
        self._key, self._mask = None, None

    def get(self, roi, shape) -> RoiMask | None:
        if roi is None or not roi.holes or shape is None:
            return None
        key = (roi, tuple(shape))
        if key != self._key:
            self._key, self._mask = key, build(roi, shape)
        return self._mask
