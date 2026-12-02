"""Deterministic writing of a figures folder: a new folder, every file created once, PNG and PDF without dates, the
plotted data, and the manifest written last (spec 004 FR-004, FR-033, FR-035, FR-038, FR-039; contract §5, §8).

Provenance: written by the lane FIG builder from spec 004 and contract §8; figkit's export rules (no dates, fonts
embedded, an exact canvas, `42:figkit/export.py:35-41`, `:78-88`) and the guide's path check
(`docs/user_manual/getting_started/scripts/figs_common.py:43`, K-DIC's own) are re-implemented; no third-party code.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from kdic.io.schema import save_npz

MANIFEST = "figures_manifest.json"
MANIFEST_SCHEMA = "kdic-figures-manifest/1"
# a drive letter, a UNC or user folder, a raw_data folder path, or a session folder tag (D-53b)
PATHLIKE = re.compile(r"[A-Za-z]:[\\/]|\\\\|/Users/|\\Users\\|raw_data[\\/]|_s\d{2}_")


def private_matches(text: str) -> list[str]:
    return [m.group(0) for m in PATHLIKE.finditer(str(text))]


def _strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def refuse_private(obj: Any) -> None:
    """Raise when any text of `obj` looks like a path or a private name (FR-033; D-53b)."""
    bad = [s for s in _strings(obj) if private_matches(s)]
    if bad:
        raise ValueError(f"a figure text holds a path or private name: {bad[0]!r}")


def new_folder(out: Path) -> Path:
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out.name} exists and is not empty; a figures folder is written once")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_new(folder: Path, name: str, data: bytes) -> Path:
    path = Path(folder) / name
    with open(path, "xb") as f:
        f.write(data)
    return path


def write_json_new(folder: Path, name: str, obj: Any) -> Path:
    text = json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False) + "\n"
    return write_new(folder, name, text.encode("utf-8"))


def write_text_new(folder: Path, name: str, text: str) -> Path:
    return write_new(folder, name, text.replace("\r\n", "\n").encode("utf-8"))


def check_type_floor(fig, floor_pt: float) -> None:
    """Refuse a figure with any text below the type floor before it is written (as `42:figkit/export.py:35-41`)."""
    from matplotlib.text import Text  # noqa: PLC0415
    small = [t.get_text() for t in fig.findobj(Text) if t.get_text().strip() and t.get_fontsize() < floor_pt]
    if small:
        raise ValueError(f"text below {floor_pt} pt: {small[0]!r}")


def render(fig, fmt: str, creator: str) -> bytes:
    import matplotlib  # noqa: PLC0415
    from kdic.figures.style import DPI, rc  # noqa: PLC0415
    buf = io.BytesIO()
    meta = {"Software": None} if fmt == "png" else {"Creator": creator, "Producer": None, "CreationDate": None,
                                                    "ModDate": None}
    with matplotlib.rc_context(rc()):
        fig.savefig(buf, format=fmt, dpi=DPI, metadata=meta, bbox_inches=None, pad_inches=0.0)
    return buf.getvalue()


def save_figure(fig, folder: Path, name: str, creator: str) -> tuple[Path, Path]:
    from kdic.figures.style import TEXT_PT  # noqa: PLC0415
    check_type_floor(fig, TEXT_PT - 0.5)
    return (write_new(folder, f"{name}.png", render(fig, "png", creator)),
            write_new(folder, f"{name}.pdf", render(fig, "pdf", creator)))


def save_data(folder: Path, arrays: Mapping[str, np.ndarray]) -> Path:
    path = Path(folder) / "figure_data.npz"
    return save_npz(path, arrays)


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(folder: Path, head: Mapping[str, Any]) -> Path:
    """figures_manifest.json, written last and once: the sha256 of every other file of the folder."""
    folder = Path(folder)
    files = {p.name: sha256_bytes(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != MANIFEST}
    return write_json_new(folder, MANIFEST, {"schema": MANIFEST_SCHEMA, **head, "files": files})
