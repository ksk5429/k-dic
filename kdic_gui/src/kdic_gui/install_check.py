"""`--verify-install`: check every file of an installed bundle against the bundle's SHA256SUMS (D-59d; UX J9).

Qt-free and engine-free, so the check starts in about a second. The manifest format is the one
packaging/pkgtools/sums.py writes: one line per file, sorted by path, `<64 lowercase hex>␠␠<POSIX path>` in UTF-8,
paths relative to the bundle root, the manifest itself not listed. Files Inno Setup's uninstaller adds at the root
(`unins000.exe`, `.dat`, `.msg`) are the only unlisted files accepted. The first mismatch in sorted path order is
reported; the sha256 of SHA256SUMS itself is printed for comparison with the release's published list.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NamedTuple

SUMS_NAME = "SHA256SUMS"
_LINE = re.compile(r"^([0-9a-f]{64})  (\S.*)$")
_INSTALLER_FILE = re.compile(r"^unins\d{3}\.(exe|dat|msg)$", re.IGNORECASE)


class Mismatch(NamedTuple):
    kind: str          # NO_MANIFEST, MALFORMED, MISSING, CHANGED, UNEXPECTED
    path: str
    detail: str


@dataclass(frozen=True)
class CheckResult:
    root: Path
    checked: int
    sums_sha256: str | None
    mismatch: Mismatch | None

    @property
    def ok(self) -> bool:
        return self.mismatch is None

    def text(self) -> str:
        if self.mismatch is None:
            return (f"verify-install: OK: {self.checked} files match SHA256SUMS in {self.root}\n"
                    f"sha256 of SHA256SUMS: {self.sums_sha256} (compare with the release's published list)")
        m = self.mismatch
        return f"verify-install: FAILED: {m.kind} {m.path} ({m.detail})"

    def as_dict(self) -> dict:
        return {"ok": self.ok, "root": str(self.root), "checked": self.checked, "sums_sha256": self.sums_sha256,
                "mismatch": None if self.mismatch is None else self.mismatch._asdict()}


class ManifestError(ValueError):
    """A SHA256SUMS line that is not `<hex>  <relative POSIX path>`, or a path listed twice."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check_path(rel: str, lineno: int) -> str:
    pure = PurePosixPath(rel)
    if "\\" in rel or pure.is_absolute() or ":" in rel or ".." in pure.parts or rel != pure.as_posix():
        raise ManifestError(f"line {lineno}: path {rel!r} is not a relative POSIX path inside the bundle")
    return rel


def read_sums(path: Path) -> list[tuple[str, str]]:
    """(sha256, relative path) pairs in file order; ManifestError on a malformed or duplicate line."""
    entries: list[tuple[str, str]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        match = _LINE.match(line)
        if match is None:
            raise ManifestError(f"line {lineno}: expected '<64 hex>  <path>', found {line[:80]!r}")
        digest, rel = match.group(1), _check_path(match.group(2), lineno)
        if rel.casefold() in seen:
            raise ManifestError(f"line {lineno}: {rel!r} is listed twice")
        seen.add(rel.casefold())
        entries.append((digest, rel))
    return entries


def _unlisted(root: Path, listed: set[str]) -> list[str]:
    found = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel == SUMS_NAME or rel.casefold() in listed:
            continue
        if "/" not in rel and _INSTALLER_FILE.match(rel):
            continue
        found.append(rel)
    return sorted(found)


def verify_install(root: Path) -> CheckResult:
    root = Path(root)
    sums = root / SUMS_NAME
    if not sums.is_file():
        return CheckResult(root, 0, None, Mismatch("NO_MANIFEST", SUMS_NAME, f"no {SUMS_NAME} in {root}"))
    sums_sha = sha256_file(sums)
    try:
        entries = read_sums(sums)
    except ManifestError as exc:
        return CheckResult(root, 0, sums_sha, Mismatch("MALFORMED", SUMS_NAME, str(exc)))
    checked = 0
    for digest, rel in sorted(entries, key=lambda e: e[1]):
        path = root / rel
        if not path.is_file():
            return CheckResult(root, checked, sums_sha, Mismatch("MISSING", rel, "listed in SHA256SUMS, not found"))
        found = sha256_file(path)
        if found != digest:
            return CheckResult(root, checked, sums_sha,
                               Mismatch("CHANGED", rel, f"expected sha256 {digest}, found {found}"))
        checked += 1
    extra = _unlisted(root, {rel.casefold() for _, rel in entries})
    if extra:
        return CheckResult(root, checked, sums_sha,
                           Mismatch("UNEXPECTED", extra[0], f"not listed in SHA256SUMS ({len(extra)} such files)"))
    return CheckResult(root, checked, sums_sha, None)
