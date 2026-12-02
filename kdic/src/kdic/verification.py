"""The verification record this build cites, and the scope guard (ARCH 4.9; KR-201, KR-225).

Provenance: written from KDIC_ARCHITECTURE.md 4.9 (specification level); no third-party code. Plan S9 part R
(R3b, R4) added the build state, the A1 text, `verify show`'s scope lines, `verify check RECORD` (by hand against
`validation/contracts/record.schema.json`, kdic-record/1) and `verify self` on the packaged fixture `_selftest/`.

kdic reads its verification status only from `kdic/_verification/record.json` (and `scope.json`), which the
harness writes at release (ARCH 2.1 rule 5). The per-run scope evaluation against `scope.json` is
`kdic.report.scope` (R1); this module keeps the build-level texts.

`verify self` (R4; D-83c): the fixture is three 256 x 256 crops of the training frames 0, 1 and 2 with the settings
of `plans/logs/S9R_selftest_band.md`; `golden.json` is written by `tools/make_selftest_golden.py` in the same way
the check runs (fresh process, NUMBA_CPU_NAME=generic, reference profile) and records its machine. On that machine
the result digest must be equal bit for bit; on any other, |du|, |dv| <= 1e-9 px (spec 002 SC-003's second-PC
value; no new threshold). The advisor's values are compared bit for bit (a theory regression). The n-conformance
check of D-83c waits for P3 (lane/S8p) and the id `S9.selftest_n_conformance`; until both are on this branch it is
printed as "not judged", never as a pass.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import resources
from pathlib import Path

from kdic.identity import code_identity, import_name_report, package_root

DEV_BUILD = "no verification record: development build"
IDENTITY_MISMATCH = "code identity differs from the verified identity"
UNVERIFIED = "unverified version"          # KR-201 (b): the literal words for no record and a mismatch (KR:1615, :1623)


def verification_dir() -> Path:
    return package_root() / "_verification"


def load_record(folder: Path | None = None) -> dict | None:
    """The record.json of `folder` (default: the package's `_verification/`), or None when there is none."""
    path = Path(folder if folder is not None else verification_dir()) / "record.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    for key in ("kvr_id", "code_identity"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError(f"{path} lacks {key!r}; it is not a verification record")
    return record


def load_scope(folder: Path | None = None) -> dict | None:
    """The scope.json beside the record (default: the package's `_verification/`), or None when there is none."""
    path = Path(folder if folder is not None else verification_dir()) / "scope.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def record_state(record: dict | None) -> str:
    """This build against `record`: "matched", "mismatch" or "none" (no record). Hashes the package only when a
    record is given."""
    if record is None:
        return "none"
    return "matched" if record["code_identity"] == code_identity() else "mismatch"


def scope_guard(record: dict | None) -> str:
    """The build-level text: no record, a mismatch, or the matching record (the per-run state is R1's)."""
    state = record_state(record)
    if state == "none":
        return DEV_BUILD
    if state == "mismatch":
        return IDENTITY_MISMATCH
    return f"verification record {record['kvr_id']} matches this build"


def software_line() -> str:
    from kdic import __version__  # noqa: PLC0415
    return f"K-DIC {__version__} (distribution pykdic), code identity {code_identity()}"


def a1_text(record: dict | None) -> str:
    """Table 6.2 row A1: the software line and the build state (KR-201 (a), (b); KR-225)."""
    state = record_state(record)
    if state == "matched":
        return (f"{software_line()}; verification record {record['kvr_id']} "
                f"(SHA256SUMS sha256 {record.get('sha256sums_sha256')})")
    return f"{software_line()}; {UNVERIFIED}; {scope_guard(record)}"


def show() -> str:
    """The text of `k-dic verify show`: the software line, the build state, the citation, one "image set:" line per
    set of scope.json (D-207b), the named limitations (D-83a) and D-81e's single-value sweep axes."""
    from kdic.report.scope import limitations  # noqa: PLC0415
    from kdic.report.statement import citation_sentence, image_set_lines  # noqa: PLC0415
    record = load_record()
    lines = [software_line(), scope_guard(record)]
    if record is not None:
        scope = load_scope()
        lines += [citation_sentence(record, scope), *image_set_lines(scope)]
        lines += [f"open limitation: {t}" for t in limitations(scope)]
        if scope is not None and scope.get("schema") == "kdic-scope/2":
            lines += [f"single-value sweep axis: {a['axis']} = {a['value']} ({a['requirement']})"
                      for a in scope["single_value_axes"]]
    lines += [f"import-name problem: {p}" for p in import_name_report()]
    return "\n".join(lines)


def build_state() -> str:
    """This build against its verification record: "matched", "mismatch" or "none"."""
    return record_state(load_record())


# ------------------------------------------------------------------ verify check RECORD (kdic-record/1, by hand)
RECORD_SCHEMA = "kdic-record/1"
VERDICTS = ("PASS", "FAIL", "FLAG", "INFO", "PENDING", "N/A", "BLOCK", "ERROR")
_REQUIRED = ("schema", "kvr_id", "kdic_version", "code_identity", "sha256sums_sha256", "lock_sha256",
             "frozen_criteria_sha256", "record_commit", "verdict_summary")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PATTERNS = {"kvr_id": re.compile(r"^KVR-[0-9]+\.[0-9]+(\.[0-9]+)?(\.dev[0-9]+)?-[0-9a-f]{8}$"),
             "record_commit": re.compile(r"^[0-9a-f]{40}$"),
             **{k: _SHA256 for k in ("code_identity", "sha256sums_sha256", "lock_sha256", "scope_sha256")}}
_SUMS_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _field_errors(key: str, value) -> list[str]:
    if key == "schema":
        return [] if value == RECORD_SCHEMA else [f"schema: {value!r} is not {RECORD_SCHEMA!r}"]
    if key == "kdic_version":
        return [] if isinstance(value, str) and value else ["kdic_version: needs a non-empty string"]
    if key in _PATTERNS:
        ok = isinstance(value, str) and _PATTERNS[key].search(value)
        return [] if ok else [f"{key}: {value!r} does not match {_PATTERNS[key].pattern}"]
    if key == "frozen_criteria_sha256":
        if not isinstance(value, dict) or not value:
            return ["frozen_criteria_sha256: needs an object with at least one frozen set"]
        return [f"frozen_criteria_sha256/{k}: {v!r} is not a sha256" for k, v in value.items()
                if not (isinstance(v, str) and _SHA256.search(v))]
    if not isinstance(value, dict):                     # verdict_summary
        return ["verdict_summary: needs an object"]
    out = [f"verdict_summary/{k}: required key missing" for k in VERDICTS if k not in value]
    for k, v in value.items():
        out += ([f"verdict_summary/{k}: key {k!r} is not allowed"] if k not in VERDICTS else
                [] if _is_count(v) else [f"verdict_summary/{k}: {v!r} is not a count (integer >= 0)"])
    return out


def record_schema_errors(doc) -> list[str]:
    """Every error of `doc` against kdic-record/1 (`validation/contracts/record.schema.json`) as 'field: message';
    [] when valid. A hand check: kdic has no jsonschema at runtime (its test compares the verdicts)."""
    if not isinstance(doc, dict):
        return ["the record is not a JSON object"]
    out = [f"{k}: required key missing" for k in _REQUIRED if k not in doc]
    for k, v in doc.items():
        out += _field_errors(k, v) if k in _REQUIRED or k == "scope_sha256" else [f"{k}: key {k!r} is not allowed"]
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# SHA256SUMS lists every other file of a record folder (plans/logs/S3b.md:210; contract gap G5, lead ruling 53 1.11 (d))
NOT_LISTED = ("SHA256SUMS", "record.json")
OUTSIDE_MANIFEST = "run_info.json"     # it records its run's manifest sha256 (api_run.RUN_INFO; ruling 58 1.35 (b))


def _unlisted(root: Path, name: str) -> list[str]:
    manifest, named = (root / name).parent / "manifest.json", None
    if Path(name).name != OUTSIDE_MANIFEST or not manifest.is_file():
        return [f"SHA256SUMS: {name}: present in the record folder and not listed"]
    with contextlib.suppress(ValueError, AttributeError):       # not JSON, or not an object: it names no manifest
        named = json.loads((root / name).read_text(encoding="utf-8")).get("manifest_sha256")
    return [] if named == _sha256(manifest) else [
        f"SHA256SUMS: {name}: not listed, and its manifest_sha256 does not name "
        f"{manifest.relative_to(root).as_posix()}"]


def _sums_problems(root: Path, record: dict) -> list[str]:
    """SHA256SUMS against the record and both ways against the folder: a listed file that is absent or differs, and
    a present file that is not listed (a run folder's run_info.json only when it names another manifest), each named."""
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        return ["SHA256SUMS: the record folder has none"]
    out, got, listed = [], _sha256(sums), set()
    if got != record.get("sha256sums_sha256"):
        out.append(f"SHA256SUMS: its sha256 {got} differs from the record's sha256sums_sha256 "
                   f"{record.get('sha256sums_sha256')}")
    for k, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), start=1):
        m = _SUMS_LINE.fullmatch(line)
        if m is None:
            out += [] if not line.strip() else [f"SHA256SUMS: line {k} is not a sha256 line"]
            continue
        listed.add(m.group(2))
        path = root / m.group(2)
        if not path.is_file():
            out.append(f"SHA256SUMS: {m.group(2)}: the file is missing")
        elif _sha256(path) != m.group(1):
            out.append(f"SHA256SUMS: {m.group(2)}: the checksum differs")
    present = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    out += [p for name in present if name not in listed and name not in NOT_LISTED for p in _unlisted(root, name)]
    return out


def _scope_problems(root: Path, record: dict) -> list[str]:
    path, named = root / "scope.json", record.get("scope_sha256")
    if named is None:
        return ["scope_sha256: the folder has a scope.json and the record names none"] if path.is_file() else []
    if not path.is_file():
        return ["scope_sha256: the record names a scope.json and the folder has none"]
    got = _sha256(path)
    return [] if got == named else [f"scope_sha256: scope.json's sha256 {got} differs from the record's {named}"]


def check_record(folder) -> tuple[str, ...]:
    """Every mismatch of a record folder (record.json, SHA256SUMS, scope.json): the record schema, SHA256SUMS
    against the record and the folder's files, scope_sha256 against scope.json, and the code identity against this
    build; () when there is none. Raises FileNotFoundError without record.json."""
    root = Path(folder)
    path = root / "record.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: {root} is not a verification record folder")
    record = json.loads(path.read_text(encoding="utf-8"))
    out = [f"record schema: {e}" for e in record_schema_errors(record)]
    if isinstance(record, dict):
        out += _sums_problems(root, record) + _scope_problems(root, record)
        here = code_identity()
        if record.get("code_identity") != here:
            out.append(f"{IDENTITY_MISMATCH} (record {record.get('code_identity')}, this build {here})")
    return tuple(out)


def check_text(folder) -> tuple[bool, str]:
    """(no mismatch, the text of `k-dic verify check RECORD`)."""
    problems = check_record(folder)
    if problems:
        return False, "\n".join(f"mismatch: {p}" for p in problems)
    kvr = json.loads((Path(folder) / "record.json").read_text(encoding="utf-8"))["kvr_id"]
    return True, f"record {kvr}: no mismatch (SHA256SUMS, record schema, scope_sha256, code identity)"


# ------------------------------------------------------------------ verify self (the packaged fixture)
SELFTEST_FILES = ("reference.tif", "static.tif", "deformed.tif", "settings.json", "golden.json")
GOLDEN_SCHEMA = "kdic-selftest-golden/1"
SC003_PX = 1e-9                         # spec 002 SC-003: a second PC within one billionth of a pixel (spec.md:224)
SELFTEST_THREADS = (1, 4)
# the n-conformance check (R-h) lives in n_conformance.py; its names are re-exported here
from kdic.n_conformance import (  # noqa: E402, F401
    N_CONFORMANCE_BAND, N_CONFORMANCE_ID, N_CONFORMANCE_POINTS, judge_n_conformance, n_conformance,
)


@contextlib.contextmanager
def selftest_paths():
    """{"reference", "static", "deformed", "settings", "golden"}: paths of the packaged fixture (importlib.resources,
    never a repository path)."""
    with contextlib.ExitStack() as stack:
        base = resources.files("kdic") / "_selftest"
        yield {name.split(".")[0]: stack.enter_context(resources.as_file(base / name)) for name in SELFTEST_FILES}


def selftest_settings():
    """The fixture settings. Their step equals S on purpose (no shared pixel between subsets, the band derivation's
    assumption (ii)), so the GPG rule-of-thumb warning on the step is silenced here only."""
    import warnings  # noqa: PLC0415
    from kdic.settings import AnalysisSettings, GPGRuleWarning  # noqa: PLC0415
    text = (resources.files("kdic") / "_selftest" / "settings.json").read_text(encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", GPGRuleWarning)
        return AnalysisSettings.from_document(json.loads(text))


def load_golden() -> dict:
    return json.loads((resources.files("kdic") / "_selftest" / "golden.json").read_text(encoding="utf-8"))


def machine_record() -> dict:
    """The machine a result was made on: CPU name and feature string as llvmlite reports them, the numpy and numba
    versions, the execution profile and the pinned NUMBA_CPU_NAME."""
    import numba  # noqa: PLC0415
    import numpy  # noqa: PLC0415
    from llvmlite import binding  # noqa: PLC0415
    return {"cpu_name": binding.get_host_cpu_name(), "cpu_features": binding.get_host_cpu_features().flatten(),
            "numpy": numpy.__version__, "numba": numba.__version__, "profile": "reference",
            "numba_cpu_name": "generic"}


def _json_floats(a) -> list:
    import numpy as np  # noqa: PLC0415
    return [None if not np.isfinite(x) else float(x) for x in np.asarray(a, dtype=float).ravel()]


def advisor_values() -> dict:
    """The advisor's noise input from the fixture's static pair and its sweep row at the fixture's subset size."""
    from kdic.api_inputs import advisor_noise  # noqa: PLC0415
    from kdic.metrology.advisor import advise  # noqa: PLC0415
    s = selftest_settings()
    with selftest_paths() as p:
        noise = advisor_noise(p["reference"], p["static"])
    advice = advise((s.subset.size,), "affine", noise.sigma_d_px, step=s.points.spacing)
    doc = {"sigma_i_gl": noise.sigma_i_gl, "grad_rms": noise.grad_rms_gl_per_px, "sigma_d": noise.sigma_d_px,
           "rows": [dict(vars(r)) for r in advice.rows]}
    return json.loads(json.dumps(doc))


def selftest_result() -> dict:
    """The fixture pair (reference, deformed) analysed in this process: digest, u, v (None where a point failed),
    the refresults/2 problems and the settings_id. Run by `verify self` in fresh processes."""
    import numpy as np  # noqa: PLC0415
    from kdic.commands.analyse import analyse  # noqa: PLC0415
    from kdic.execution import Execution  # noqa: PLC0415
    from kdic.io.export import result_arrays  # noqa: PLC0415
    from kdic.io.schema import validate  # noqa: PLC0415
    s = selftest_settings()
    noise = advisor_values()["sigma_i_gl"]
    with selftest_paths() as p:
        res = analyse([p["reference"], p["deformed"]], s, noise=noise, execution=Execution(profile="reference"))
    valid = np.asarray(res.valid)
    return {"result_digest": res.blocks["result_digest"], "settings_id": s.settings_id,
            "u": _json_floats(np.where(valid, res.u, np.nan)[-1]),
            "v": _json_floats(np.where(valid, res.v, np.nan)[-1]),
            "refresults_errors": list(validate(result_arrays(res)))}


def _child_main() -> None:
    print(json.dumps({"machine": machine_record(), **selftest_result()}))


def run_selftest_child(threads: int) -> dict:
    """`selftest_result` in a fresh process with NUMBA_NUM_THREADS = `threads` and NUMBA_CPU_NAME=generic."""
    env = {**os.environ, "NUMBA_NUM_THREADS": str(threads), "NUMBA_CPU_NAME": "generic",
           "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads)}
    code = "from kdic.verification import _child_main; _child_main()"
    out = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"the self-test process at {threads} thread(s) failed: {out.stderr.strip()[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def compare_result(golden: dict, got: dict, machine: dict) -> tuple[bool, str]:
    """The fixture result against `golden`: bit for bit (result digest) on the golden's machine, |du|, |dv| <=
    SC003_PX elsewhere; the failed points must agree on any machine."""
    if got["settings_id"] != golden["settings_id"]:
        return False, f"settings_id {got['settings_id']} is not the golden's {golden['settings_id']}"
    for comp in ("u", "v"):
        if [x is None for x in got[comp]] != [x is None for x in golden[comp]]:
            return False, f"the failed points differ from the golden's ({comp})"
    if machine == golden["machine"]:
        if got["result_digest"] == golden["result_digest"]:
            return True, "result_digest equal to the golden's, bit for bit (the golden's machine)"
        return False, f"result_digest differs from the golden's on the golden's machine ({got['result_digest']})"
    worst = {c: max((abs(a - b) for a, b in zip(got[c], golden[c]) if a is not None), default=0.0) for c in "uv"}
    text = (f"another machine ({machine['cpu_name']}, golden {golden['machine']['cpu_name']}): |du| <= "
            f"{worst['u']:.3g} px, |dv| <= {worst['v']:.3g} px")
    if max(worst.values()) <= SC003_PX:
        return True, f"{text}, within {SC003_PX:g} px (spec 002 SC-003)"
    return False, f"{text}, outside {SC003_PX:g} px (spec 002 SC-003)"


def compare_advisor(golden: dict, got: dict) -> tuple[bool, str]:
    """The advisor's values against the golden's, bit for bit (a theory regression)."""
    diffs = [k for k in ("sigma_i_gl", "grad_rms", "sigma_d") if got.get(k) != golden.get(k)]
    if len(got.get("rows", ())) != len(golden.get("rows", ())):
        diffs.append("rows")
    else:
        diffs += [f"rows[{i}].{k}" for i, (a, b) in enumerate(zip(golden["rows"], got["rows"]))
                  for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    return (True, "equal to the golden's, bit for bit") if not diffs else (False, "differs in " + ", ".join(diffs))


def selftest() -> tuple[bool, str]:
    """(every judged check passed, the text of `k-dic verify self`)."""
    golden, ok, lines = load_golden(), True, [f"identity: {code_identity()}"]
    problems = import_name_report()
    lines += [f"import names: {'OK' if not problems else '; '.join(problems)}"]
    ok &= not problems
    for n in SELFTEST_THREADS:
        got = run_selftest_child(n)
        if n == SELFTEST_THREADS[0]:
            errs = got["refresults_errors"]
            lines.append("refresults/2: the fixture result validates" if not errs else
                         "refresults/2: " + "; ".join(errs))
            ok &= not errs
        good, text = compare_result(golden, got, got["machine"])
        lines.append(f"threads {n}: {'PASS' if good else 'FAIL'}: {text}")
        ok &= good
    good, text = compare_advisor(golden["advisor"], advisor_values())
    lines.append(f"advisor: {'PASS' if good else 'FAIL'}: {text}")
    ok &= good
    state, text = n_conformance()
    lines.append(f"n-conformance: {text}")
    ok &= state != "FAIL"
    lines.append(f"verify self: {'PASS' if ok else 'FAIL'}" + (" (n-conformance not judged)" if state == "not judged"
                                                                else ""))
    return bool(ok), "\n".join(lines)