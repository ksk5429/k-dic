"""Build `kdic/io/heldout_sha256.json`, the shipped list of held-back image hashes (lane RAW, D-64d).

Provenance: written from D-64d, ARCH §7.7 (the dev/test split) and the register's own fields (specification
level); no third-party code.

    python -I -m kdic.io.heldout_build --repo <project root> --data-root <KDIC_DATA_ROOT> [--check]

Rule. For every register entry whose split.json row is "test", the held-back images are its files with an image
suffix (IMAGE_SUFFIXES: the formats the image-input layer can open) taken from (a) the entry's `files_sha256` and
(b) the lines of the dataset SHA256SUMS that lie under the entry's `path`, when the register pins that file
(`hashes.sums_file_sha256`; for a path under validation/datasets/, the SHA256SUMS of the deepest folder above it
that has one). Only sha256 values are read: the tool opens the
register, split.json and SHA256SUMS text files, never an image. It refuses sources that disagree: split.json made
for another register, a SHA256SUMS whose sha256 differs from the register's `sums_file_sha256`, or a held-back
hash that is also a dev-row file (byte-identical images on both sides need a person's decision). A test entry
with no listed image is named under `not_covered` with the reason. `--check` compares instead of writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath

from kdic.io import heldout

SPLIT_REL = "validation/criteria/split.json"
REGISTER_REL = "kdic_design/dataset_register.json"
DATASETS_REL = "validation/datasets"
IMAGE_SUFFIXES = (".arw", ".bmp", ".dib", ".exr", ".hdr", ".jp2", ".jpe", ".jpeg", ".jpg", ".pbm", ".pfm", ".pgm",
                  ".pic", ".png", ".pnm", ".ppm", ".pxm", ".ras", ".sr", ".tif", ".tiff", ".webp")
RULE = ("files with an image suffix of every register entry whose split.json row is 'test', from the entry's "
        "files_sha256 and from the dataset SHA256SUMS lines under the entry's path; sha256 values only")
ARCHIVE_SUFFIXES = (".7z", ".bz2", ".gz", ".rar", ".tar", ".tgz", ".xz", ".zip")
_SUM_LINE = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")


class SourceMismatchError(ValueError):
    """The register, split.json and the SHA256SUMS files disagree; the list is not built."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_image(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in IMAGE_SUFFIXES


def _paths(field: str) -> list[str]:
    """The register `path` field as paths: '; '-separated, '{a, b}' expanded, a trailing '(...)' note dropped."""
    out = []
    for part in field.split(";"):
        part = re.sub(r"\s*\(.*\)\s*$", "", part.strip())
        brace = re.fullmatch(r"(.*)\{(.*)\}(.*)", part)
        out += [brace[1] + x.strip() + brace[3] for x in brace[2].split(",")] if brace else ([part] if part else [])
    return out


def _sums(data_root: Path, folder: str, cache: dict) -> tuple[str, list[tuple[str, str]]]:
    if folder not in cache:
        p = data_root / folder / "SHA256SUMS"
        raw = p.read_bytes()
        lines = []
        for k, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            if line.strip():
                m = _SUM_LINE.fullmatch(line.strip())
                if not m:
                    raise SourceMismatchError(f"{DATASETS_REL}/{folder}/SHA256SUMS line {k} is not a sha256 line")
                lines.append((m[1].lower(), m[2]))
        cache[folder] = (_sha(raw), lines)
    return cache[folder]


def _sums_folder(data_root: Path, rel: str) -> tuple[str, str]:
    parts = PurePosixPath(rel).parts
    for k in range(len(parts), 0, -1):
        folder = "/".join(parts[:k])
        if (data_root / folder / "SHA256SUMS").is_file():
            return folder, "/".join(parts[k:])
    raise SourceMismatchError(f"no SHA256SUMS above {DATASETS_REL}/{rel} under the data root {data_root}")


def _entry_hashes(e: dict, data_root: Path, cache: dict) -> tuple[set[str], int, int]:
    """(image sha256 values, listed files of any kind, listed archives) of one register entry."""
    listed = [(f["sha256"].lower(), f["path"]) for f in e.get("files_sha256") or []]
    prefix_root = DATASETS_REL + "/"
    pinned = (e.get("hashes") or {}).get("sums_file_sha256")
    for path in _paths(e.get("path") or ""):
        if not pinned or not path.startswith(prefix_root):
            continue
        folder, prefix = _sums_folder(data_root, path[len(prefix_root):])
        sums_sha, lines = _sums(data_root, folder, cache)
        if pinned != sums_sha:
            raise SourceMismatchError(f"{e['vd_id']}: the register pins {DATASETS_REL}/{folder}/SHA256SUMS at "
                                      f"{pinned}, the file's sha256 is {sums_sha}")
        listed += [(h, rel) for h, rel in lines if not prefix or rel == prefix or rel.startswith(prefix + "/")]
    archives = sum(PurePosixPath(path).suffix.lower() in ARCHIVE_SUFFIXES for _, path in listed)
    return {h for h, path in listed if _is_image(path)}, len(listed), archives


def build(register_path, split_path, data_root) -> dict:
    """The list as a JSON-ready dict (see the module docstring for the rule)."""
    reg_bytes, split_bytes = Path(register_path).read_bytes(), Path(split_path).read_bytes()
    split_doc = json.loads(split_bytes)
    if split_doc.get("register_sha256") != _sha(reg_bytes):
        raise SourceMismatchError(f"split.json was made for register {split_doc.get('register_sha256')}, the "
                                  f"register's sha256 is {_sha(reg_bytes)}")
    split = split_doc["split"]
    entries = {e["vd_id"]: e for e in json.loads(reg_bytes)["entries"]}
    if set(split) != set(entries):
        raise SourceMismatchError(f"split.json and the register list different entries: "
                                  f"{sorted(set(split) ^ set(entries))}")
    cache: dict = {}
    held, not_covered, archives, dev = {}, {}, {}, set()
    for vd_id in sorted(entries):
        images, n_listed, n_archives = _entry_hashes(entries[vd_id], Path(data_root), cache)
        if split[vd_id] == "dev":
            dev |= images
            continue
        if split[vd_id] != "test":
            raise SourceMismatchError(f"{vd_id}: split.json row {split[vd_id]!r} is neither dev nor test")
        if n_archives:
            archives[vd_id] = n_archives
        if images:
            held[vd_id] = {"name": entries[vd_id]["name"], "sha256": sorted(images)}
        elif n_archives:
            not_covered[vd_id] = (f"only archives are hashed ({n_archives}); the images inside them are not "
                                  "listed, so an extracted copy is not recognised")
        else:
            not_covered[vd_id] = ("its listed files hold no image (by suffix)" if n_listed else
                                  f"the register records no sha256 for its files ({entries[vd_id].get('path')})")
    both = sorted({h for v in held.values() for h in v["sha256"]} & dev)
    if both:
        raise SourceMismatchError(f"{len(both)} held-back image hashes are also dev-row files, for example "
                                  f"{both[0]}; a person decides which side they belong to")
    return {
        "schema": heldout.SCHEMA, "decision": "D-64d", "available_from": heldout.GUARD, "rule": RULE,
        "image_suffixes": list(IMAGE_SUFFIXES),
        "generated_by": "python -I -m kdic.io.heldout_build --repo <project root> --data-root <KDIC_DATA_ROOT>",
        "sources": {"split": {"path": SPLIT_REL, "sha256": _sha(split_bytes)},
                    "register": {"path": REGISTER_REL, "sha256": _sha(reg_bytes)},
                    "sha256sums": {f"{DATASETS_REL}/{k}/SHA256SUMS": v[0] for k, v in sorted(cache.items())}},
        "counts": {"held_out_entries": len(held), "sha256": len({h for v in held.values() for h in v["sha256"]})},
        "archives_listed": {"note": "archives of test entries; an image inside one is recognised only when its "
                                    "extracted file is listed too", "entries": archives},
        "not_covered": not_covered,
        "held_out": held,
    }


def render(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True, help="project root holding the register and split.json")
    ap.add_argument("--data-root", type=Path, required=True, help="KDIC_DATA_ROOT (validation/datasets)")
    ap.add_argument("--check", action="store_true", help="compare with the shipped file instead of writing it")
    a = ap.parse_args(argv)
    doc = build(a.repo / REGISTER_REL, a.repo / SPLIT_REL, a.data_root)
    text = render(doc)
    out = Path(__file__).with_name(heldout.DATA_NAME)
    if a.check:
        same = out.is_file() and out.read_text(encoding="utf-8") == text
        print(f"{out}: {'matches' if same else 'DIFFERS FROM'} its sources")
        return 0 if same else 1
    out.write_bytes(text.encode("utf-8"))
    print(f"wrote {out}: {doc['counts']['sha256']} sha256 values from {doc['counts']['held_out_entries']} test "
          f"entries; not covered: {', '.join(doc['not_covered']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
