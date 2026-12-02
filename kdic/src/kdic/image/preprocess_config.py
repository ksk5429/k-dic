"""The preprocessing configuration `kdic-preprocess-config/1`: one frozen object from a TOML or JSON file (spec 003
FR-002, FR-005, FR-026; contract §2, §3).

Provenance: written by lane PREP builder A from spec 003 and its contract (specification level); no third-party
code. The file is read with the standard library only (`tomllib`, `json`).

- Every key is optional except `schema`; an unknown section or key is refused, naming it, never ignored.
- Every fault of a file is collected first and refused at once in one `PreprocessRefused` (FR-005).
- Paths are kept as given (Unicode allowed, KR-001); relative paths resolve from the configuration file's folder
  (`base_dir`), which the record keeps as `config_dir` so that a replay resolves them the same way.
- `identity` is True only when no operation is named (FR-001; F17/CHK009): `raw.grey = "mean4"` is the reader's
  own method, and `checks.waive_exposure_iso` changes no image.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

from kdic.image.preprocess_errors import (
    R_BITS, R_CONFIG, R_CROP, R_DARK, R_FILE, R_FLAT, R_LOWPASS, R_RAW, R_SATURATION, PreprocessRefused,
)
from kdic.settings import canonical_json

CONFIG_SCHEMA = "kdic-preprocess-config/1"
RAW_GREY_METHODS = ("mean4", "green_channel")       # D-73c; green_channel = (G1 + G2) / 2 only (D-75b)
SECTIONS: dict[str, tuple[str, ...]] = {
    "raw": ("grey",), "bit_depth": ("data_bits", "rescale"), "saturation": ("mask",), "dark": ("files", "sha256"),
    "flat": ("files", "sha256", "dark_files", "dark_sha256"), "checks": ("waive_exposure_iso",),
    "crop": ("x0", "y0", "width", "height"), "mask": ("file", "sha256"), "distortion": ("file", "sha256"),
    "lowpass": ("sigma", "size"),
}
SUFFIXES = (".toml", ".json")
_HEX = re.compile(r"[0-9a-f]{64}")
_FIX_KEY = "correct the key or remove it (contract §3 lists the keys of kdic-preprocess-config/1)"


def _refuse_if(refusals: list) -> None:
    if refusals:
        raise PreprocessRefused(refusals)


@dataclass(frozen=True)
class FileRef:
    path: str                       # as given (Unicode paths allowed, KR-001)
    sha256: str | None = None       # if given, the file must match it

    def __post_init__(self) -> None:
        bad = []
        if not isinstance(self.path, str) or not self.path.strip():
            bad.append((R_CONFIG, f"a file path must be a non-empty string, got {self.path!r}", "give the path"))
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or not _HEX.fullmatch(self.sha256.lower()):
                bad.append((R_FILE, f"the checksum {self.sha256!r} of {self.path} is not 64 hex characters",
                            "give the file's sha256 or remove the checksum"))
            else:
                object.__setattr__(self, "sha256", self.sha256.lower())
        _refuse_if(bad)


def _files(name: str, value, minimum: int = 1) -> tuple[FileRef, ...]:
    files = tuple(value)
    if len(files) < minimum or not all(isinstance(f, FileRef) for f in files):
        raise PreprocessRefused([(R_CONFIG, f"{name} needs at least {minimum} file", f"list the {name}")])
    if len({f.sha256 is None for f in files}) > 1:
        raise PreprocessRefused([(R_FILE, f"{name}: give a checksum for every file or for none",
                                  "list one sha256 per file, in the same order")])
    return files


@dataclass(frozen=True)
class DarkSpec:
    files: tuple[FileRef, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", _files("dark.files", self.files))


@dataclass(frozen=True)
class FlatSpec:
    files: tuple[FileRef, ...]
    dark_files: tuple[FileRef, ...]  # darks at the flat frames' exposure time and ISO

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", _files("flat.files", self.files))
        object.__setattr__(self, "dark_files", _files("flat.dark_files", self.dark_files))


@dataclass(frozen=True)
class DistortionSpec:
    file: FileRef                   # a kdic-distortion/1 file, applied after correlation (D-73a)


@dataclass(frozen=True)
class LowpassSpec:
    sigma: float
    size: int

    def __post_init__(self) -> None:
        bad = []
        s = self.sigma
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0:
            bad.append((R_LOWPASS, f"lowpass.sigma = {s!r} is not a finite number > 0", "use a positive sigma"))
        else:
            object.__setattr__(self, "sigma", float(s))
        z = self.size
        if isinstance(z, bool) or not isinstance(z, int) or z < 3 or z % 2 == 0:
            bad.append((R_LOWPASS, f"lowpass.size = {z!r} is not an odd whole number of at least 3",
                        "use an odd size, for example 7"))
        _refuse_if(bad)


def _check_fields(c: "PreprocessConfig") -> list:
    bad = []
    if c.raw_grey is not None and c.raw_grey not in RAW_GREY_METHODS:
        bad.append((R_RAW, f"raw.grey = {c.raw_grey!r} is not one of {RAW_GREY_METHODS} (one green photosite is "
                    "not offered, D-75b)", "remove raw.grey, or use green_channel"))
    if c.data_bits is not None and (isinstance(c.data_bits, bool) or not isinstance(c.data_bits, int)
                                    or not 1 <= c.data_bits <= 64):
        bad.append((R_BITS, f"bit_depth.data_bits = {c.data_bits!r} is not a whole number of bits",
                    "give the data bits, for example 12"))
    r = c.rescale
    if r is not None and (isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r) or r <= 0):
        bad.append((R_BITS, f"bit_depth.rescale = {r!r} is not a finite number > 0", "give a positive factor"))
    if c.saturation_mask is False:
        bad.append((R_SATURATION, "saturation.mask = false: saturated pixels are always masked, in the images when "
                    "an operation changes grey values, otherwise by the analysis (D-75c)",
                    "remove saturation.mask or set it true"))
    elif c.saturation_mask is not None and c.saturation_mask is not True:
        bad.append((R_CONFIG, f"saturation.mask = {c.saturation_mask!r} is not true or false", "write true"))
    if c.crop is not None:
        crop = tuple(c.crop)
        ok = len(crop) == 4 and all(isinstance(v, int) and not isinstance(v, bool) for v in crop)
        if not ok or crop[0] < 0 or crop[1] < 0 or crop[2] < 1 or crop[3] < 1:
            bad.append((R_CROP, f"crop (x0, y0, width, height) = {crop!r} is not four whole numbers with x0, y0 "
                        ">= 0 and width, height >= 1", "draw the crop inside the image"))
    for name, tp in (("dark", DarkSpec), ("flat", FlatSpec), ("mask", FileRef), ("distortion", DistortionSpec),
                     ("lowpass", LowpassSpec)):
        if getattr(c, name) is not None and not isinstance(getattr(c, name), tp):
            bad.append((R_CONFIG, f"{name} must be a {tp.__name__}", f"build {name} with {tp.__name__}"))
    if not isinstance(c.waive_exposure_iso_check, bool):
        bad.append((R_CONFIG, "checks.waive_exposure_iso must be true or false", "write true or false"))
    return bad


@dataclass(frozen=True)
class PreprocessConfig:
    raw_grey: str | None = None
    data_bits: int | None = None
    rescale: float | None = None
    saturation_mask: bool | None = None
    dark: DarkSpec | None = None
    flat: FlatSpec | None = None
    crop: tuple[int, int, int, int] | None = None
    mask: FileRef | None = None
    distortion: DistortionSpec | None = None
    lowpass: LowpassSpec | None = None
    waive_exposure_iso_check: bool = False
    base_dir: str | None = None     # the configuration file's folder (relative paths); not part of config_sha256

    def __post_init__(self) -> None:
        _refuse_if(_check_fields(self))
        if self.rescale is not None:
            object.__setattr__(self, "rescale", float(self.rescale))
        if self.crop is not None:
            object.__setattr__(self, "crop", tuple(self.crop))

    @property
    def identity(self) -> bool:
        ops = (self.data_bits, self.rescale, self.dark, self.flat, self.crop, self.mask, self.distortion,
               self.lowpass)
        return self.raw_grey in (None, "mean4") and self.saturation_mask is not True and all(v is None for v in ops)

    def resolve(self, ref: FileRef) -> Path:
        p = Path(ref.path)
        return p if p.is_absolute() or self.base_dir is None else Path(self.base_dir) / p

    def to_mapping(self) -> dict:
        """The canonical mapping of the file: the keys given, paths as given (no base_dir)."""
        m: dict[str, Any] = {"schema": CONFIG_SCHEMA}
        if self.raw_grey is not None:
            m["raw"] = {"grey": self.raw_grey}
        bits = {k: v for k, v in (("data_bits", self.data_bits), ("rescale", self.rescale)) if v is not None}
        if bits:
            m["bit_depth"] = bits
        if self.saturation_mask is not None:
            m["saturation"] = {"mask": self.saturation_mask}
        if self.dark is not None:
            m["dark"] = _file_list(self.dark.files, "files", "sha256")
        if self.flat is not None:
            m["flat"] = {**_file_list(self.flat.files, "files", "sha256"),
                         **_file_list(self.flat.dark_files, "dark_files", "dark_sha256")}
        if self.waive_exposure_iso_check:
            m["checks"] = {"waive_exposure_iso": True}
        if self.crop is not None:
            m["crop"] = dict(zip(("x0", "y0", "width", "height"), self.crop))
        for name, ref in (("mask", self.mask), ("distortion", self.distortion and self.distortion.file)):
            if ref is not None:
                m[name] = {"file": ref.path, **({"sha256": ref.sha256} if ref.sha256 else {})}
        if self.lowpass is not None:
            m["lowpass"] = {"sigma": self.lowpass.sigma, "size": self.lowpass.size}
        return json.loads(canonical_json(m))

    @property
    def config_sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_mapping()).encode("ascii")).hexdigest()

    @classmethod
    def from_mapping(cls, m: Mapping, base_dir: str | None = None) -> "PreprocessConfig":
        return _from_mapping(cls, m, base_dir)

    @classmethod
    def from_record(cls, record: Mapping) -> "PreprocessConfig":
        """Rebuild the configuration from a `kdic-preprocess/1` record or a results file's `meta.preprocess`."""
        if record.get("identity") and "config" not in record:
            return cls()
        return _from_mapping(cls, record["config"], record.get("config_dir"))


def _file_list(files, key: str, sha_key: str) -> dict:
    out: dict[str, Any] = {key: [f.path for f in files]}
    if files and files[0].sha256 is not None:
        out[sha_key] = [f.sha256 for f in files]
    return out


class _Reader:
    """Typed reads of one mapping that collect every fault instead of stopping at the first."""

    def __init__(self, m: Mapping) -> None:
        self.m, self.bad = m, []

    def get(self, section: str, key: str, kind: str, rule: str = R_CONFIG):
        sec = self.m.get(section)
        if not isinstance(sec, Mapping) or key not in sec:
            return None
        v = sec[key]
        ok = {"str": isinstance(v, str), "bool": isinstance(v, bool),
              "int": isinstance(v, int) and not isinstance(v, bool),
              "num": isinstance(v, (int, float)) and not isinstance(v, bool),
              "strs": isinstance(v, list) and all(isinstance(s, str) for s in v)}[kind]
        if not ok:
            words = {"str": "a string", "bool": "true or false", "int": "a whole number", "num": "a number",
                     "strs": "a list of strings"}[kind]
            self.bad.append((rule, f"{section}.{key} = {v!r} is not {words}", f"write {section}.{key} as {words}"))
            return None
        return v

    def refs(self, section: str, key: str, sha_key: str, rule: str) -> tuple[FileRef, ...] | None:
        paths, shas = self.get(section, key, "strs"), self.get(section, sha_key, "strs", R_FILE)
        if paths is None:
            if shas is not None:
                self.bad.append((R_FILE, f"{section}.{sha_key} is given without {section}.{key}", f"list {key}"))
            return None
        if not paths:
            self.bad.append((rule, f"{section}.{key} is empty", f"list at least one file in {section}.{key}"))
            return None
        if shas is not None and len(shas) != len(paths):
            self.bad.append((R_FILE, f"{section}.{sha_key} has {len(shas)} checksums for {len(paths)} files",
                             "give one sha256 per file, in the same order"))
            return None
        return self.wrap(lambda: tuple(FileRef(p, None if shas is None else s)
                                       for p, s in zip(paths, shas or [None] * len(paths))))

    def wrap(self, build):
        try:
            return build()
        except PreprocessRefused as exc:
            self.bad.extend(exc.refusals)
            return None


def _structure(m: Mapping) -> list:
    bad = []
    if "schema" not in m:
        bad.append((R_CONFIG, "the configuration has no schema line", f'write schema = "{CONFIG_SCHEMA}"'))
    elif m["schema"] != CONFIG_SCHEMA:
        bad.append((R_CONFIG, f"schema {m['schema']!r} is not {CONFIG_SCHEMA!r} (this K-DIC reads "
                    f"{CONFIG_SCHEMA} only)", "correct the schema line"))
    for section, value in m.items():
        if section == "schema":
            continue
        if section not in SECTIONS:
            bad.append((R_CONFIG, f"unknown section or key {section!r}", _FIX_KEY))
        elif not isinstance(value, Mapping):
            bad.append((R_CONFIG, f"{section} must be a section (a table of keys), got {value!r}", _FIX_KEY))
        else:
            bad += [(R_CONFIG, f"unknown key {section}.{k}", _FIX_KEY) for k in value if k not in SECTIONS[section]]
    return bad


def _from_mapping(cls, m: Mapping, base_dir: str | None) -> PreprocessConfig:
    if not isinstance(m, Mapping):
        raise PreprocessRefused([(R_CONFIG, f"the configuration is not a table of keys: {m!r}", "write a table")])
    r = _Reader(m)
    r.bad += _structure(m)
    kw: dict[str, Any] = {"raw_grey": r.get("raw", "grey", "str", R_RAW),
                          "data_bits": r.get("bit_depth", "data_bits", "int", R_BITS),
                          "rescale": r.get("bit_depth", "rescale", "num", R_BITS),
                          "saturation_mask": r.get("saturation", "mask", "bool")}
    waive = r.get("checks", "waive_exposure_iso", "bool")
    kw["waive_exposure_iso_check"] = bool(waive)
    dark = r.refs("dark", "files", "sha256", R_DARK)
    kw["dark"] = None if dark is None else r.wrap(lambda: DarkSpec(dark))
    flat = r.refs("flat", "files", "sha256", R_FLAT)
    flat_dark = r.refs("flat", "dark_files", "dark_sha256", R_FLAT)
    if flat is not None and flat_dark is None:
        r.bad.append((R_FLAT, "flat.files needs flat.dark_files (darks at the flat frames' exposure time and ISO)",
                      "list the flat frames' own dark frames in flat.dark_files"))
    elif flat is None and flat_dark is not None:
        r.bad.append((R_FLAT, "flat.dark_files is given without flat.files", "list the flat frames"))
    kw["flat"] = None if flat is None or flat_dark is None else r.wrap(lambda: FlatSpec(flat, flat_dark))
    crop = [r.get("crop", k, "int", R_CROP) for k in SECTIONS["crop"]]
    cr = m.get("crop") if isinstance(m.get("crop"), Mapping) else {}     # a scalar is refused by _structure
    given = [k for k in SECTIONS["crop"] if k in cr]
    if given and len(given) != 4:
        r.bad.append((R_CROP, f"crop gives {given} only; x0, y0, width and height go together",
                      "give all four crop keys"))
    kw["crop"] = tuple(crop) if all(v is not None for v in crop) else None
    for name in ("mask", "distortion"):
        path, sha = r.get(name, "file", "str"), r.get(name, "sha256", "str", R_FILE)
        if path is None and sha is not None:
            r.bad.append((R_FILE, f"{name}.sha256 is given without {name}.file", f"give {name}.file"))
        ref = None if path is None else r.wrap(lambda p=path, s=sha: FileRef(p, s))
        kw[name] = ref if name == "mask" or ref is None else DistortionSpec(ref)
    sigma, size = r.get("lowpass", "sigma", "num", R_LOWPASS), r.get("lowpass", "size", "int", R_LOWPASS)
    lp = m.get("lowpass") if isinstance(m.get("lowpass"), Mapping) else {}
    if ("sigma" in lp) != ("size" in lp):
        r.bad.append((R_LOWPASS, "lowpass.sigma and lowpass.size go together", "give both, or neither"))
    kw["lowpass"] = None if sigma is None or size is None else r.wrap(lambda: LowpassSpec(sigma, size))
    try:
        cfg = cls(**kw, base_dir=base_dir)
    except PreprocessRefused as exc:
        r.bad.extend(exc.refusals)
        cfg = None
    _refuse_if(list(dict.fromkeys(r.bad)))
    return cfg


def load_preprocess_config(path) -> PreprocessConfig:
    """A `.toml` or `.json` configuration file; every fault is refused at once (`PreprocessRefused`)."""
    p = Path(path)
    if p.suffix.lower() not in SUFFIXES:
        raise PreprocessRefused([(R_CONFIG, f"{p.name}: a preprocessing file is .toml or .json, not "
                                  f"{p.suffix or 'without a suffix'!r}", "save it as .toml or .json")])
    if not p.is_file():
        raise FileNotFoundError(f"preprocessing file not found: {p}")
    text = p.read_text(encoding="utf-8-sig")
    try:
        data = tomllib.loads(text) if p.suffix.lower() == ".toml" else json.loads(text)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessRefused([(R_CONFIG, f"{p.name} is not valid {p.suffix[1:].upper()}: {exc}",
                                  "correct the file's syntax")]) from exc
    return PreprocessConfig.from_mapping(data, base_dir=str(p.resolve().parent))


CONFIG_FIELDS = tuple(f.name for f in fields(PreprocessConfig))
