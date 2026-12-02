"""GPG Table 6.1 hardware rows H1-H12 and the calibration rows C1-C6 (ARCH 4.3; KR-200).

Provenance: written from validation/GPG_NOTES.md Tables A and B (GPG2 ch. 6) and
validation/contracts/table61.schema.json (specification level); no third-party code.

Every value is a non-empty string. "N/A" is always written with its reason; values K-DIC cannot know read
"not provided" and are never guessed (KR-200). The hardware rows come from a `hardware.json` sidecar.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

NOT_PROVIDED = "not provided"
NA_SYNTHETIC = "N/A (synthetic: dicbench render)"
NA_2D = "N/A (2D)"
NA_IDEAL_OPTICS = "N/A (ideal optics)"
NA_LOAD_STEPS = "N/A (frames are load steps)"
NA_NO_CALIBRATION = "N/A (no calibration)"
_BARE_NA = re.compile(r"N/A\s*")

# field -> (row, GPG item, status)
_H_ROWS = {
    "camera": ("H1", "Camera manufacturer and model", "required"),
    "image_size": ("H2", "Image size", "required"),
    "lens": ("H3", "Lens manufacturer and model, focal length, aperture", "required"),
    "fov": ("H4", "Field of view", "required"),
    "image_scale": ("H5", "Image scale", "required"),
    "stereo_angle": ("H6", "Stereo angle", "required for stereo"),
    "sod": ("H7", "Stand-off distance", "required"),
    "acquisition_rate": ("H8", "Image acquisition rate", "required"),
    "exposure_time": ("H9", "Exposure time", "required"),
    "patterning": ("H10", "Patterning technique", "required"),
    "feature_size": ("H11", "Approximate pattern feature size", "required"),
    "image_noise": ("H12", "Image noise", "recommended"),
}
_C_ROWS = {
    "target": ("C1", "Calibration target model and serial number", "recommended"),
    "image_centre": ("C2", "Image centre", "recommended"),
    "focal_length": ("C3", "Focal length (from the calibration)", "recommended"),
    "lens_distortion": ("C4", "Lens-distortion model and parameters", "recommended"),
    "stereo": ("C5", "Stereo angle and camera distance (from the calibration)", "stereo only"),
    "quality": ("C6", "Calibration quality metric(s)", "recommended"),
}
_METHOD_FIELDS = ("feature_size_method", "image_noise_method")


def _check_values(obj: object, names) -> None:
    for name in names:
        value = getattr(obj, name)
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a str, got {value!r}")
        if not value.strip():
            raise ValueError(f"{name} is empty; write a value, 'not provided' or 'N/A (reason)'")
        if _BARE_NA.fullmatch(value):
            raise ValueError(f"{name} is a bare 'N/A'; write 'N/A (reason)'")


@dataclass(frozen=True)
class HardwareRecord:
    """Rows H1-H12 of GPG Table 6.1. H11 and H12 carry the name of the method that produced them."""

    camera: str = NOT_PROVIDED
    image_size: str = NOT_PROVIDED
    lens: str = NOT_PROVIDED
    fov: str = NOT_PROVIDED
    image_scale: str = NOT_PROVIDED
    stereo_angle: str = NA_2D
    sod: str = NOT_PROVIDED
    acquisition_rate: str = NOT_PROVIDED
    exposure_time: str = NOT_PROVIDED
    patterning: str = NOT_PROVIDED
    feature_size: str = NOT_PROVIDED
    image_noise: str = NOT_PROVIDED
    feature_size_method: str | None = None
    image_noise_method: str | None = None

    def __post_init__(self) -> None:
        _check_values(self, _H_ROWS)
        for name in _METHOD_FIELDS:
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or a non-empty str")

    @classmethod
    def synthetic(cls) -> HardwareRecord:
        """Explicit N/A values for a dicbench render (GN Table A, "how we fill it")."""
        return cls(camera=NA_SYNTHETIC, lens=NA_IDEAL_OPTICS, sod=NA_SYNTHETIC, acquisition_rate=NA_LOAD_STEPS,
                   exposure_time=NA_SYNTHETIC)

    def rows(self) -> tuple[tuple[str, str, str, str], ...]:
        """(row, item, value, status) for H1-H12 in order."""
        return tuple((row, item, getattr(self, name), status) for name, (row, item, status) in _H_ROWS.items())

    def method(self, row: str) -> str | None:
        return {"H11": self.feature_size_method, "H12": self.image_noise_method}.get(row)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> HardwareRecord:
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown hardware.json keys: {unknown}; known: {sorted(known)}")
        return cls(**data)

    @classmethod
    def from_json(cls, path: str | Path) -> HardwareRecord:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class CameraCalibration:
    """Rows C1-C6 (GPG2 6.2.2, recommended). `CameraCalibration.none()` is the explicit no-calibration record."""

    target: str = NOT_PROVIDED
    image_centre: str = NOT_PROVIDED
    focal_length: str = NOT_PROVIDED
    lens_distortion: str = NOT_PROVIDED
    stereo: str = NA_2D
    quality: str = NOT_PROVIDED
    lens_model_sha256: str | None = None      # K-DIC's own lens text in row C4: its lens file's sha256 (ruling 79 (c))

    def __post_init__(self) -> None:
        _check_values(self, _C_ROWS)
        if self.lens_model_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", str(self.lens_model_sha256)):
            raise ValueError(f"lens_model_sha256 must be a sha256 (64 hex digits), got {self.lens_model_sha256!r}")

    @classmethod
    def none(cls) -> CameraCalibration:
        return cls(**{name: NA_NO_CALIBRATION for name in _C_ROWS if name != "stereo"})

    def rows(self) -> tuple[tuple[str, str, str, str], ...]:
        return tuple((row, item, getattr(self, name), status) for name, (row, item, status) in _C_ROWS.items())

    def to_dict(self) -> dict:
        return asdict(self)
