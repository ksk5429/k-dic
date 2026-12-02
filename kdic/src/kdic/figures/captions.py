"""Caption files and the index: `caption.md` for people, `caption.json` for programs (with the facts and the
provenance), and `index.md` for the folder (spec 004 FR-030-FR-036, FR-044; contract §5, §7).

Provenance: written by the lane FIG builder from spec 004 and contract §7; the caption files follow the guide's
(status, caption, alt text, source; `docs/user_manual/getting_started/scripts/figs_common.py:93-110`, K-DIC's own)
and the author's caption form (STY2:407-414, at most two sentences and 70 words); no third-party code.
"""
from __future__ import annotations

import importlib.metadata as md
from pathlib import Path

from kdic.figures import style
from kdic.figures.notes import SECTIONS

SCHEMA = "kdic-figure-caption/1"
TEMPLATE = "kdic-run-figures/1"
CAPTION_WORDS_MAX = 70           # SFIG.caption_words_max (STY2:407-414)
LIBRARIES = ("matplotlib", "numpy", "pillow", "fonttools")
MACHINE_DEPENDENT = ("provenance.run.results_file.sha256", "provenance.run.manifest_sha256",
                     "provenance.floor_run.results_file.sha256", "provenance.floor_run.manifest_sha256")
TITLES = {"counts": "Counts", "conventions": "Conventions", "scale": "Scale", "display": "Display",
          "floor": "Noise floor", "labels": "Labels", "gpg_6_2": "GPG Table 6.2 (effective settings)",
          "source": "Source"}


def libraries() -> dict[str, str]:
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "not installed"
    return out


def drawn_by(run) -> dict:
    import kdic  # noqa: PLC0415
    from kdic.identity import code_identity  # noqa: PLC0415
    from kdic.verification import load_record, scope_guard  # noqa: PLC0415
    ident = code_identity()
    return {"version": kdic.__version__, "code_identity": ident, "scope_guard": scope_guard(load_record()),
            "same_build_as_run": ident == run.meta["code"]["code_identity"]}


def run_block(run, frame_image: int | None) -> dict:
    e0 = run.entries[0]
    block = {"folder": run.name, "run_id": run.run_id, "result_digest": run.result_digest,
             "results_file": {"name": "result_refresults2.npz", "sha256": run.results_sha256},
             "manifest_sha256": run.manifest_sha256,
             "settings_id_requested": run.requested.settings_id, "settings_id_effective": run.effective.settings_id,
             "scale": None if run.scale is None else run.effective.to_dict()["scale"], "roi": run.roi,
             "release": dict(run.release), "code_identity": run.meta["code"]["code_identity"],
             "version": run.meta["code"]["version"], "reference_image": {"name": e0.name, "sha256": e0.sha256}}
    if frame_image is not None:
        e = run.entries[frame_image]
        block["frame_image"] = {"name": e.name, "sha256": e.sha256}
    return block


def provenance(run, floor, request: dict, frame_image: int | None, drawn: dict, floor_frame: int | None = None) -> dict:
    return {"run": run_block(run, frame_image), "floor_run": None if floor is None else run_block(floor, floor_frame),
            "drawn_by": drawn, "libraries": libraries(), "template": TEMPLATE, "request": request,
            "machine_dependent": list(MACHINE_DEPENDENT)}


def footer(run, drawn: dict, extra: tuple[str, ...] = ()) -> list[str]:
    """FR-036 for the run whose results the figure draws (the floor figure: the floor run, lead note D-89 item 4);
    "drawn by" when the drawing build is not the one that made that run."""
    same = drawn["code_identity"] == run.meta["code"]["code_identity"]
    segs = style.footer_segments(run.release, run.run_id, run.result_digest, None if same else drawn["version"])
    return segs + list(extra)


def caption_doc(name: str, kind: str, quantity: str | None, frame: int | None, unit: str, caption: str, alt: str,
                notes: dict, display: dict, facts, gpg: list, labels: list, prov: dict, files: dict) -> dict:
    words = len(caption.split())
    if words > CAPTION_WORDS_MAX or caption.count(". ") > 1:
        raise ValueError(f"the caption of {name} has {words} words or more than two sentences")
    return {"schema": SCHEMA, "figure": name, "kind": kind, "quantity": quantity, "frame": frame, "unit": unit,
            "caption": caption, "status": style.STATUS, "alt": alt, "notes": {k: notes[k] for k in SECTIONS},
            "files": files, "display": display, "facts": facts.to_list(), "gpg_6_2": gpg, "labels": labels,
            "provenance": prov}


def caption_md(doc: dict) -> str:
    out = [f"# {doc['figure']}", "", f"**Caption.** {doc['caption']}", "", f"**Status.** {doc['status']}", "",
           f"**Alt text.** {doc['alt']}", "", "## Figure notes", ""]
    for key in SECTIONS:
        out += [f"### {TITLES[key]}", ""]
        if key == "gpg_6_2":
            out += ["| Row | Item | Value |", "|---|---|---|"]
            out += [f"| {r['row']} | {r['item']} | {str(r['value']).replace('|', '/')} |" for r in doc["gpg_6_2"]]
        else:
            out += [f"- {line}" for line in doc["notes"][key]] or ["- none"]
        out.append("")
    files = doc["files"]
    out += ["### Files", ""] + [f"- {k.upper()}: {v['name']} (sha256 {v['sha256']})" for k, v in files.items()]
    return "\n".join(out) + "\n"


def index_md(run, entries: list[dict], not_drawn: list[str], warnings: list[str]) -> str:
    """Every figure with its caption and status, linked by relative paths (FR-044)."""
    out = [f"# Figures of run {run.name}", "",
           f"Run id {run.run_id}; result digest {run.result_digest}. Made by `k-dic figures`. The run's text report: "
           f"`k-dic report <run folder>` (run folder {run.name}).", "", f"Status: {style.STATUS}.", "",
           "| Figure | Caption | Status | Files |", "|---|---|---|---|"]
    for e in entries:
        n = e["name"]
        links = ", ".join(f"[{t}]({n}{ext})" for t, ext in (("PNG", ".png"), ("PDF", ".pdf"),
                                                            ("notes", ".caption.md"), ("data", ".caption.json")))
        out.append(f"| {n} | {e['caption']} | {style.STATUS} | {links} |")
    out.append("")
    if not_drawn:
        out += ["Not drawn:", ""] + [f"- {x}" for x in not_drawn] + [""]
    if warnings:
        out += ["Warnings:", ""] + [f"- {w}" for w in warnings] + [""]
    out += ["Plotted data: [figure_data.npz](figure_data.npz). Manifest (written last): "
            "[figures_manifest.json](figures_manifest.json).", ""]
    return "\n".join(out)


def files_block(png: Path, pdf: Path) -> dict:
    from kdic.figures.save import sha256_bytes  # noqa: PLC0415
    return {"png": {"name": png.name, "sha256": sha256_bytes(png)},
            "pdf": {"name": pdf.name, "sha256": sha256_bytes(pdf)}}
