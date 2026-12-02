"""The run report's sections from S8's attached documents (plan S9 part R, R5; KR-200, KR-203 (d), KR-204, KR-222,
KR-223 (c); D-81m): the bias ledger with its caveat, the kappa-calibrated sigma with D-81m's label, A9d with the
VSG-study verdicts and the gauge table.

Provenance: written by S9 part R from plans/S8_S9_TRACKS.md R5 and the contract
validation/contracts/kdic_s8_outputs.schema.json (specification level); no third-party code. Every document is
read through A0's `floors_io.load_document`, which checks it against the contract (W7 of review round 2); this
module only formats it. A calibration or gauge document must name this run (its manifest and result digest). The
calibrated sigma appears only here and in the calibration record; the exports keep the predicted sigma (D-81m).
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

CALIBRATED_LABEL = "calibrated on a static (abbreviated) floor: a lower bound on the noise during the test"  # D-81m
BIAS_CAVEAT = "These evaluations are necessary but not sufficient; unknown bias errors may remain."   # KR-203 (d)
KINDS = ("bias", "calibration", "vsg-study", "gauges")


def _t(v) -> str:
    return "n/a" if v is None else str(v)


def _check_run(kind: str, doc: Mapping, run: Mapping) -> None:
    named = doc.get("run") or {}
    for key in ("result_digest", "manifest_sha256"):
        if named.get(key) != run[key]:
            raise ValueError(f"the attached kdic-{kind}/1 document was made for another run ({key} "
                             f"{named.get(key)}, this run {run[key]}); attach the document of this run")


def bias_section(doc: Mapping) -> str:
    lines = [f"Bias evaluations (KR-203; ledger {doc['ledger_id']}). {doc['caveat']}", "",
             "| Item | Status | Value | SE | Dataset | Reason |", "|---|---|---|---|---|---|"]
    lines += [f"| {i['name']} | {i['status']} | {_t(i['value'])} | {_t(i['se'])} | {_t(i['dataset'])} | "
              f"{_t(i['reason'])} |" for i in doc["items"]]
    return "\n".join(lines)


def calibration_section(doc: Mapping) -> str:
    head = (f"Calibrated sigma ({CALIBRATED_LABEL}); status {doc['status']}, floor {_t(doc['floor_id'])} "
            f"({doc['floor_compliance']}); kappa by block bootstrap. The exports keep the predicted sigma (D-81m).")
    if doc["status"] != "computed":
        return f"{head}\n\nNot computed: {_t(doc['reason'])}"
    lines = [head, "", "| Component | kappa | 95 % CI | RMS predicted sigma (px) | calibrated sigma (px) | points | "
             "flag |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {c['component']} | {c['kappa']} | [{c['ci_low']}, {c['ci_high']}] | {c['rms_sigma_pred']} | "
              f"{c['kappa'] * c['rms_sigma_pred']:.6g} | {c['n_points']} | {_t(c['flag'])} |"
              for c in doc["components"]]
    return "\n".join(lines)


def vsg_section(doc: Mapping) -> str:
    lines = [f"A9d VSG study, {v['component']}: {v['verdict']} (relative change {v['relative_change']} against "
             f"{v['threshold']}, VSG {v['vsg_pair_px'][0]} and {v['vsg_pair_px'][1]} px)" for v in doc["verdicts"]]
    lines += [f"Selected: {_t(doc['selected'])} (mode {doc['mode']}).", "",
              "| Component | VSG (px) | Peak | Floor (k = 1) | Verdict |", "|---|---|---|---|---|"]
    lines += [f"| {r['component']} | {r['vsg_px']} | {r['peak']} | {r['floor_k1']} | {r['verdict']} |"
              for r in doc["table"]]
    return "\n".join(lines)


def gauges_section(doc: Mapping) -> str:
    s = doc["strain"]
    lines = [f"Gauges on the {s['method']} strain ({s['measure']}, VSG {s['vsg_px']} px); per frame values and sigma.",
             "", "| Gauge | Kind | Points | Area (px²) | VSG (px) | exx | eyy | exy | sigma (exx, eyy, exy) | Reason |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for g in doc["gauges"]:
        v, sg = g.get("values") or {}, g.get("sigma") or {}
        lines.append(f"| {g['id']} | {g['kind']} | {_t(g.get('n_points'))} | {_t(g.get('area_px2'))} | "
                     f"{_t(g.get('vsg_px'))} | {_t(v.get('exx'))} | {_t(v.get('eyy'))} | {_t(v.get('exy'))} | "
                     f"{_t(sg.get('exx'))}, {_t(sg.get('eyy'))}, {_t(sg.get('exy'))} | {_t(g.get('reason'))} |")
    labels = sorted({g["sigma_label"] for g in doc["gauges"] if g.get("sigma_label")})
    return "\n".join(lines + [""] + [f"Sigma: {t}." for t in labels])


TITLES = {"bias": "Bias (KR-203)", "calibration": "Calibrated uncertainty (KR-222)",
          "vsg-study": "VSG study (A9d, KR-204)", "gauges": "Virtual gauges (KR-112)"}
_SECTIONS = {"bias": bias_section, "calibration": calibration_section, "vsg-study": vsg_section,
             "gauges": gauges_section}


def sections(folders: Mapping[str, str | Path | None], run: Mapping) -> tuple[tuple[str, str], ...]:
    """(kind, markdown) for every attached folder, in KINDS order; `run` holds this run's result_digest and
    manifest_sha256. Raises ValueError for a document that breaks its contract or names another run."""
    from kdic.metrology.floors_io import load_document  # noqa: PLC0415
    out = []
    for kind in KINDS:
        folder = folders.get(kind)
        if folder is None:
            continue
        doc = load_document(folder, kind)
        if kind in ("calibration", "gauges"):
            _check_run(kind, doc, run)
        out.append((kind, _SECTIONS[kind](doc)))
    return tuple(out)
