"""Code identity and the import-name check (ARCH 4.9; KR-153, KR-225).

Provenance: written from KDIC_ARCHITECTURE.md 4.9 and KR-153/225 (specification level); no third-party code.

`code_identity()` is the sha256 over every file of the installed package in sorted path order, except
`_verification/` and `__pycache__/`, so recording a verification does not change what was verified.

Unit SCOPE-LINE-2 (the lead's rulings 1 and 2 of 26 Nov): inside a `one_identity()` block the installed package is
hashed once: the block's first `code_identity()` hashes it, and every later call in the block, in the same thread,
gives that digest. The value lives in a `contextvars.ContextVar` that the block sets and resets (try/finally), so it
never outlives the call that opened the block and never crosses to another thread; a given `root` is always hashed.
Outside a block nothing is kept.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib.metadata as md
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Iterator, Sequence

DISTRIBUTION = "pykdic"
EXCLUDED_DIRS = {"_verification", "__pycache__"}
# the package's digest in this thread's open `one_identity()` block: None outside a block, "" before its first hash
_BLOCK: contextvars.ContextVar[str | None] = contextvars.ContextVar("kdic_identity_block", default=None)


def package_root() -> Path:
    return Path(__file__).resolve().parent


@contextlib.contextmanager
def one_identity() -> Iterator[None]:
    """A block in which `code_identity()` hashes the installed package once (module docstring); a block opened inside
    another uses the outer one, and the value is dropped when the outermost block ends."""
    if _BLOCK.get() is not None:
        yield
        return
    token = _BLOCK.set("")
    try:
        yield
    finally:
        _BLOCK.reset(token)


def code_identity(root: Path | None = None) -> str:
    """sha256 over (relative POSIX path, NUL, sha256 of the bytes, LF) of every file, in sorted path order; the
    installed package's (`root` None) is hashed once inside a `one_identity()` block."""
    held = _BLOCK.get() if root is None else None
    if held:
        return held
    root = Path(root) if root is not None else package_root()
    files = sorted((p for p in root.rglob("*") if p.is_file()
                    and not EXCLUDED_DIRS & set(p.relative_to(root).parts)),
                   key=lambda p: p.relative_to(root).as_posix())
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(p.read_bytes()).hexdigest().encode("ascii") + b"\n")
    digest = h.hexdigest()
    if held == "":                                       # the block's first hash: kept for the rest of the block
        _BLOCK.set(digest)
    return digest


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _editable_init(dist) -> Path | None:
    """kdic/__init__.py of the source tree an editable pykdic was installed from (PEP 610's direct_url.json: the
    tree's root, whose package is src/kdic), else None (CMD-7)."""
    from urllib.parse import urlparse  # noqa: PLC0415  (only a report needs them)
    from urllib.request import url2pathname  # noqa: PLC0415
    try:
        doc = json.loads(dist.read_text("direct_url.json") or "{}")
        if not doc.get("dir_info", {}).get("editable"):
            return None
        return Path(url2pathname(urlparse(doc["url"]).path)).resolve() / "src" / "kdic" / "__init__.py"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def import_name_report(module: ModuleType | None = None, search_path: Sequence[str] | None = None) -> tuple[str, ...]:
    """Problems with the `kdic` import name, or () when there are none (KR-153).

    The unrelated PyPI package `kdic` installs a module `kDic`, which merges with `kdic` on a case-insensitive
    file system such as NTFS. This checks that `kdic.__file__` lies in the pykdic installation, that
    `kdic.__version__` is pykdic's, and that no distribution named `kdic` is installed.
    """
    if module is None:
        import kdic as module  # noqa: PLC0415  (the package itself, imported lazily)
    problems: list[str] = []
    try:
        dist = md.distribution(DISTRIBUTION)
    except md.PackageNotFoundError:
        dist = None
        problems.append("distribution pykdic is not installed; kdic was imported from a source tree")
    here = Path(getattr(module, "__file__", "") or "").resolve()
    if dist is not None:
        own = Path(dist.locate_file("kdic/__init__.py")).resolve()
        if here not in (own, _editable_init(dist)):
            problems.append(f"kdic.__file__ = {here} is not under the pykdic installation ({own.parent})")
        version = getattr(module, "__version__", None)
        if version != dist.version:
            problems.append(f"kdic.__version__ = {version!r} differs from the pykdic distribution {dist.version!r}")
    found = md.distributions(path=list(search_path)) if search_path is not None else md.distributions()
    for other in found:
        if _norm(other.metadata["Name"] or "") == "kdic":
            top = (other.read_text("top_level.txt") or "").split()
            problems.append(f"unrelated distribution 'kdic' {other.version} is installed (top level {top}); its "
                            "module kDic merges with kdic on a case-insensitive file system such as NTFS (KR-153)")
    return tuple(problems)
