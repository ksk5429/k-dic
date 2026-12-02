"""The texts of a clock-tie output bring-up record: its README (D-44b README contents: what, when, device and USB id,
settings, the command; here also the approval, the wiring and the verdict) and the reasons a check gives. No serial
number: it stays in identity.json."""
from __future__ import annotations

WIRING_DOC = "validation/monitor_speckle/TIE_WIRING.md"
WIRING = ("PFI 0/P1.0 (terminal 1) to AI 7 (AI 7+, terminal 31)",
          "AI 15 (AI 7-, terminal 32) to D GND (terminal 5)",
          "nothing else connected to the device")
FILES = ("manifest.json (the rule, the approval, software versions), listing.json (devices; serial numbers only "
         "here and in identity.json), identity.json, ai_int16.bin (raw ai7 codes, int16), ai_blocks.csv (read "
         "brackets), markers.csv (every write on port1/line0 with its host bracket), edges.csv (the edges found on "
         "ai7, their writes and plateau levels), results.json (read-backs, baseline, levels, edges, the tie fit), "
         "run_end.json, SHA256SUMS")


def _v(x: float | None) -> str:
    return "not measured" if x is None else f"{x:.4f}"


def level_text(edge_no: int, band_v: tuple[float, float], level: bool, m: float | None) -> str:
    """Why the online level check stopped the train before the next write."""
    want = f"{'high' if level else 'low'} ({band_v[0]:.1f} to {band_v[1]:.1f} V)"
    got = "no samples" if m is None else f"{m:.3f} V"
    return f"edge {edge_no}: the tie input read {got} where the line was written {want}; the level check stopped the train"


def baseline_text(base: dict, high_min_v: float) -> str:
    """Why the baseline check (before any output task) failed; a line already high is named as such."""
    text = (f"the tie input did not read the line's pulled-down low level before any output (median "
            f"{base['median_v']}, sd {base['sd_v']} V): check the wiring (TIE_WIRING.md); no output was written")
    if base["median_v"] is not None and base["median_v"] >= high_min_v:
        text += ("; the line reads already high, so an earlier program may still drive it: unplug the 6212's USB "
                 "cable, plug it in again (its lines start as inputs) and run again")
    return text


def _writes_text(results: dict | None) -> str:
    if results is None:
        return "The bring-up stopped on an error; markers.csv lists every write made before it."
    out = results["outputs"]
    if out["n_writes"] == 0:
        return ("No output was written: the baseline check failed, so the output task on port1/line0 was never "
                "created.")
    levels = "".join(str(v) for v in out["levels_written"])
    return (f"Writes on {out['line']}: {out['n_writes']} (levels in order: {levels}); the line was left low. "
            f"Output task: {out['output_task']}.")


def _checks_text(r: dict | None) -> list[str]:
    if r is None:
        return []
    base, e, tie = r["levels"]["baseline"], r["edges"], r["tie"]
    hb, lb = r["levels"]["high_band_v"], r["levels"]["low_band_v"]
    lines = [f"- Baseline before any output: median {_v(base['median_v'])} V, sd {_v(base['sd_v'])} V "
             f"({'in' if base['in_band'] else 'NOT in'} the low band {lb[0]} to {lb[1]} V).",
             f"- Train: {r['train']['n_edges_planned']} edges planned {r['train']['gap_s']} s apart; "
             + ("complete" if r["train"]["complete"] else f"stopped: {r['train']['stop_reason']}")
             + (f"; early checks left undecided (samples later than 0.1 s): {early['undecided']}."
                if (early := r["train"].get("early_check")) else "."),
             f"- Edges on ai7: {e['found']} found for {e['expected']} writes; {len(e['missing'])} missing, "
             f"{len(e['extra'])} extra.",
             f"- Levels: {sum(p['in_band'] for p in r['levels']['plateaus'])} of {len(r['levels']['plateaus'])} "
             f"plateaus in band (high {hb[0]} to {hb[1]} V, low {lb[0]} to {lb[1]} V; {r['levels']['band_source']})."]
    if tie.get("status") == "ok":
        f, b = tie["fit"], tie["bracket_stats"]
        lines.append(f"- Host-DAQ tie fit (health view; {tie['edges_used']}): rate {f['rate_ppm']:.1f} +- "
                     f"{f['sigma_rate_ppm']:.1f} ppm, epoch sd {f['sigma_epoch_ns'] / 1e3:.1f} us, residual rms "
                     f"{f['residual_rms_us']:.1f} us (max {f['residual_max_abs_us']:.1f} us), "
                     f"{f['n_outside_bracket']} outside their bracket plus the fit's own 3 sd, Birge ratio "
                     f"{f['birge_ratio']:.2f}; write brackets {b.get('min_us', 0):.0f} / {b.get('median_us', 0):.0f} "
                     f"/ {b.get('max_us', 0):.0f} us (min / median / max).")
    else:
        lines.append(f"- Host-DAQ tie fit: not provided ({tie.get('reason')}).")
    return lines


def readme_text(c: dict) -> str:
    """``c``: name, state, verdict, results (or None), device, usb (usbid.readme_words), session, when, command,
    decision, n_edges, gap_s, version."""
    r = c.get("results")
    head = "INCOMPLETE" if c["state"] == "INCOMPLETE" else ("PASSED" if r and r["passed"] else "FAILED")
    parts = [f"# {c['name']}", "", f"**{head}**: {c['verdict']}", "",
             f"NI USB-6212 clock-tie output bring-up (D-69c) by kdic-acquire {c['version']} (session {c['session']}, "
             f"{c['when']:%Y-%m-%d %H:%M} local).", "",
             f"Device: NI USB-6212, DAQmx name {c['device']}, {c['usb']}; the serial number is in identity.json "
             "and listing.json only.", "",
             f"Approval: {c['decision']} (kdic_acquire.approvals of the SA2 bring-up build; never a plan or an "
             "option).", "",
             f"Command: `{c['command'] or 'kdic_acquire.ni.tiebringup.tie_bringup() called from Python'}`", "",
             f"Wiring ({WIRING_DOC}; terminal numbers from NI's USB-6212 Specifications, Figure 1, USB-6212 Screw "
             "Terminal Pinout):"]
    parts += [f"- {w};" for w in WIRING[:-1]] + [f"- {WIRING[-1]}.", ""]
    parts += [f"What was done: the driver listing and the device identity (reads); one AI task on ai7 only (DIFF, "
              f"+-10 V, 10 kS/s); a 0.5 s baseline with no output task; then the output task on port1/line0 and "
              f"{c['n_edges']} writes {c['gap_s']} s apart (high, low, ...), each bracketed by host QPC stamps, with "
              "the input's level checked right after each write (samples from 5 ms after it, read within 0.1 s) "
              "and again before the next write. No analog output, no other line, no counter output and no device "
              "setting was written.", "", _writes_text(r), ""]
    checks = _checks_text(r)
    if checks:
        parts += ["Checks:"] + checks + [""]
    parts += [f"Files: {FILES}.", ""]
    return "\n".join(parts)
