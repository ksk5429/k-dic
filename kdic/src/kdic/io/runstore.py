"""Run folder and its index keyed by the full file name, frame and sha256 (ARCH 4.8; KR-113, KR-116).

Provenance: written from KR-116 and KDIC_ARCHITECTURE.md 4.8 (specification level); no third-party code.

- A key is never a stem or a Qt-style base name: `<frame>:<full file name>:<sha256>`.
- Nothing is written beside the input images: the run folder may not lie in an image folder, and it is
  created only after that check. Image folders may be read-only.
- Two inputs with the same full file name and sha256 (the same image listed twice) raise an error naming both.
- A series reads its predecessor by frame from the run's own index, never by guessing a file name.
- Results are never rewritten; a used run folder is never reused.
- A portable run (lead ruling 73 (a)) records each image path relative to a stated base folder, in POSIX form, and the
  base relative to the run folder (`image_base`); an image outside the base is refused, and so is a run folder outside
  it, so `image_base` is '..' steps only and names no folder. Opening it resolves the paths against
  `<run folder>/<image_base>`, wherever the tree now lies. Without a base the index is as before.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from kdic.io.schema import load_npz, save_npz

INDEX = "index.json"
MANIFEST = "manifest.json"
ERROR_FILE = "error.json"
INDEX_SCHEMA = "kdic-run-index/1"
IMAGE_BASE = "image_base"           # a portable run's base folder, relative to the run folder (ruling 73 (a))
PORTABLE_RULE = ("portable run (lead ruling 73 (a)): every image path is recorded relative to the base folder, and "
                 "the run folder names the base by a relative path")


class DuplicateKeyError(ValueError):
    """Two inputs would produce the same result key (KR-116 (c))."""


def run_error(folder: str | Path) -> str | None:
    """The reason in a run folder's error.json (`kdic.run_analysis` writes it when a run ends in an error; CRIT-3);
    None when the folder has none or it cannot be read."""
    try:
        reason = json.loads((Path(folder) / ERROR_FILE).read_text(encoding="utf-8")).get("reason")
    except (OSError, ValueError, AttributeError):
        return None
    return reason if isinstance(reason, str) and reason else None


def folder_name_refusals(run_root: str | Path | None) -> list[str]:
    """A run folder path with a part ending in a dot or a space: Windows removes that ending when it makes the folder,
    so the run could not reach its own files (CRIT-4)."""
    if run_root is None:
        return []
    bad = [part for part in Path(run_root).parts if part not in (".", "..") and part.endswith((".", " "))]
    return [f"run folder: the folder name {part!r} of {run_root} ends in a dot or a space, which Windows removes when "
            "it makes the folder; fix: choose a folder name without that ending" for part in bad]


def _refusal(cause: str, fix: str, next_step: str) -> str:
    return f"{PORTABLE_RULE}; {cause}; fix: {fix}; next step: {next_step}"


def portable_refusals(paths: Sequence[str | Path | None], base: str | Path | None,
                      run_root: str | Path | None) -> list[str]:
    """Every refusal of a portable run with this base (rule, cause, fix, next step); [] when it can be written, and
    [] for base None (a default run, which these rules do not concern)."""
    if base is None:
        return []
    base = Path(base).resolve()
    if not base.is_dir():
        return [_refusal(f"the base {base} is not a folder", "give the folder that holds every image of the run",
                         "analyse again with that base")]
    if run_root is None:
        return [_refusal("a portable run needs a run folder, and none was given",
                         "give a run folder (out), or analyse without a base", "analyse again")]
    out = [_refusal(f"the image {Path(p).resolve()} lies outside the base {base}",
                    "choose a base folder that holds every image, or copy the image into the base",
                    "analyse again with that base and those images")
           for p in paths if p is not None and not Path(p).resolve().is_relative_to(base)]
    try:
        rel = Path(os.path.relpath(base, Path(run_root).resolve()))
    except ValueError as exc:
        out.append(_refusal(f"the run folder {run_root} cannot name the base {base} by a relative path ({exc})",
                            "put the run folder and the base on one drive", "analyse again with that run folder"))
        return out
    if any(part != ".." for part in rel.parts):      # it would name the folders between them (round 2, WARN 2)
        out.append(_refusal(f"the run folder {run_root} does not lie inside the base {base}, so its record would "
                            f"name folders outside the run and the base ({rel.as_posix()})",
                            "put the run folder inside the base folder, for example <base>/runs/<name>",
                            "analyse again with that run folder"))
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class IndexEntry:
    frame: int
    name: str           # full file name, extension included
    path: str           # full source path (Unicode-safe)
    sha256: str

    @property
    def key(self) -> str:
        return f"{self.frame}:{self.name}:{self.sha256}"


class RunStore:
    def __init__(self, root: Path, entries: tuple[IndexEntry, ...] = (), image_base: Path | None = None) -> None:
        self.root = Path(root)
        self.entries = entries
        self.image_base = image_base    # a portable run's base, resolved (None: the paths are absolute)

    @classmethod
    def create(cls, root: str | Path | None = None, *, parent: str | Path | None = None) -> RunStore:
        """Reserve a run folder: `root` itself, or a new uniquely named folder under `parent`."""
        if (root is None) == (parent is None):
            raise ValueError("give exactly one of root or parent")
        path = Path(root) if root is not None else Path(parent) / f"run-{uuid.uuid4().hex[:12]}"
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(f"run folder {path} exists and is not empty; results are never rewritten")
        return cls(path)

    @classmethod
    def open(cls, root: str | Path) -> RunStore:
        data = json.loads((Path(root) / INDEX).read_text(encoding="utf-8"))
        if data.get("schema") != INDEX_SCHEMA:
            raise ValueError(f"{root} has no {INDEX_SCHEMA} index")
        entries = tuple(IndexEntry(**e) for e in data["entries"])
        if IMAGE_BASE not in data:
            return cls(Path(root), entries)
        base = (Path(root) / data[IMAGE_BASE]).resolve()          # the run's own base, wherever the tree lies now
        return cls(Path(root), tuple(IndexEntry(e.frame, e.name, str(base / e.path), e.sha256) for e in entries),
                   base)

    def register_series(self, images: Sequence[str | Path], *, base: str | Path | None = None
                        ) -> tuple[IndexEntry, ...]:
        """Hash the images (frame 0 is the reference), check the keys and the location, write the index. With a
        base (a portable run, ruling 73 (a)) each path is recorded relative to it; an image outside it is refused."""
        if self.entries:
            raise ValueError("this run already has a series")
        paths = [Path(p).resolve() for p in images]
        if not paths:
            raise ValueError("a series needs at least one image")
        root = self.root.resolve()
        for p in paths:
            if root == p.parent or root.is_relative_to(p.parent):
                raise ValueError(f"run folder {root} lies in the image folder {p.parent}; nothing is written "
                                 "beside the input images (KR-116)")
        head: dict[str, str] = {}
        if base is not None:
            refusals = portable_refusals(paths, base, root)
            if refusals:
                raise ValueError("; ".join(refusals))
            base = Path(base).resolve()
            head[IMAGE_BASE] = Path(os.path.relpath(base, root)).as_posix()
        shown = [str(p) if base is None else p.relative_to(base).as_posix() for p in paths]
        entries = tuple(IndexEntry(i, p.name, s, sha256_file(p)) for i, (p, s) in enumerate(zip(paths, shown)))
        seen: dict[tuple[str, str], IndexEntry] = {}
        by_path: dict[str, IndexEntry] = {}
        for e in entries:
            other = seen.get((e.name, e.sha256)) or by_path.get(e.path)
            if other is not None:
                raise DuplicateKeyError(f"frames {other.frame} ({other.path}) and {e.frame} ({e.path}) give the "
                                        f"same result key: {e.name} with sha256 {e.sha256[:12]}")
            seen[(e.name, e.sha256)] = e
            by_path[e.path] = e
        self.root.mkdir(parents=True, exist_ok=True)
        self._write_new(INDEX, json.dumps({"schema": INDEX_SCHEMA, "entries": [asdict(e) for e in entries], **head},
                                          ensure_ascii=False, indent=1, sort_keys=True))
        self.entries = entries
        self.image_base = base
        return entries

    def entry(self, frame: int) -> IndexEntry:
        if not 0 <= frame < len(self.entries):
            raise ValueError(f"frame {frame} is not in the run index (0..{len(self.entries) - 1})")
        return self.entries[frame]

    def predecessor(self, frame: int) -> IndexEntry:
        if frame < 1:
            raise ValueError("the reference frame has no predecessor")
        return self.entry(frame - 1)

    def frame_path(self, frame: int) -> Path:
        e = self.entry(frame)
        return self.root / "frames" / f"{e.frame:05d}__{e.sha256[:16]}.npz"

    def write_frame(self, frame: int, arrays: Mapping[str, np.ndarray]) -> Path:
        path = self.frame_path(frame)
        if path.exists():
            raise FileExistsError(f"{path} exists; results are never rewritten")
        path.parent.mkdir(exist_ok=True)
        return save_npz(path, {k: np.asarray(v) for k, v in arrays.items()})

    def read_frame(self, frame: int) -> dict[str, np.ndarray]:
        return load_npz(self.frame_path(frame))

    def write_json(self, name: str, obj: Any) -> Path:
        if not self.entries:
            raise ValueError("register the series before writing into the run folder")
        return self._write_new(name, json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True))

    def finalize_manifest(self) -> Path:
        """manifest.json: sha256 of every file of the run folder (written last)."""
        files = {p.relative_to(self.root).as_posix(): sha256_file(p)
                 for p in sorted(self.root.rglob("*")) if p.is_file() and p.name != MANIFEST}
        return self._write_new(MANIFEST, json.dumps({"files": files}, indent=1, sort_keys=True))

    def _write_new(self, name: str, text: str) -> Path:
        path = self.root / name
        with open(path, "x", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")
        return path
