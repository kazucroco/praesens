"""Run the test suites and write a results summary for the test report.

    python tools/test_report.py                       # both suites
    python tools/test_report.py recognition/tests     # just one
    python tools/test_report.py -- -k "not real_model"  # extra pytest args after --

Writes test-results/<date>_<machine>.md (and the raw JUnit XML next to it)
with: when the run happened, the environment (OS, CPU, GPU, Python and key
package versions), a pass/fail/skip count per test file, and every test that
didn't pass with its reason.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as md
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITES = ["recognition/tests", "tests"]
PACKAGES = ["pytest", "fastapi", "numpy", "faiss-cpu", "opencv-python-headless", "opencv-python",
            "insightface", "onnxruntime", "onnxruntime-gpu", "requests", "httpx"]


def environment() -> list[tuple[str, str]]:
    env = [
        ("OS", f"{platform.system()} {platform.release()} ({platform.version()})"),
        ("Machine", platform.node()),
        ("CPU", _cpu_name()),
        ("GPU", _gpu_name()),
        ("Python", sys.version.split()[0]),
    ]
    try:
        import onnxruntime as ort
        env.append(("ONNX Runtime providers", ", ".join(ort.get_available_providers())))
    except ImportError:
        pass
    versions = []
    for p in PACKAGES:
        try:
            versions.append(f"{p} {md.version(p)}")
        except md.PackageNotFoundError:
            pass
    env.append(("Packages", ", ".join(versions)))
    env.append(("Git commit", _run(["git", "rev-parse", "--short", "HEAD"]) or "unknown"))
    for var in ("TEST_DB_API_URL", "HOSTNAME", "PRAESENS_CTX_ID"):
        if os.environ.get(var):
            env.append((var, os.environ[var]))
    return env


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _cpu_name() -> str:
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
        if out:
            return out.splitlines()[0]
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _gpu_name() -> str:
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return out.replace("\n", "; ") if out else "none detected (nvidia-smi not found)"


def parse_junit(path: Path):
    """[(file, test name, outcome, message)] from a JUnit XML file."""
    rows = []
    for case in ET.parse(path).getroot().iter("testcase"):
        file = case.get("file") or case.get("classname", "").replace(".", "/") + ".py"
        name = case.get("name")
        outcome, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            el = case.find(tag)
            if el is not None:
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (el.get("message") or "").strip().splitlines()[0][:200] if el.get("message") else ""
                break
        rows.append((file, name, outcome, msg))
    return rows


def write_summary(out: Path, started: dt.datetime, seconds: float, suites: list[str], rows) -> None:
    totals = defaultdict(int)
    per_file: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for file, _, outcome, _ in rows:
        totals[outcome] += 1
        per_file[file][outcome] += 1
    cols = ["passed", "failed", "error", "skipped"]

    lines = [f"# Test results: {started:%Y-%m-%d %H:%M} ({started:%Z}{started:%z})", ""]
    lines += ["## Summary", "",
              f"- Suites: {', '.join(suites)}",
              f"- Tests run: {len(rows)} in {seconds:.1f} s",
              "- " + ", ".join(f"{c.capitalize()}: {totals[c]}" for c in cols), ""]
    lines += ["## Environment", "", "| | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in environment()]
    lines += ["", "## By test file", "",
              "| File | Passed | Failed | Errors | Skipped |", "|---|---|---|---|---|"]
    for f in sorted(per_file):
        c = per_file[f]
        lines.append(f"| {f} | {c['passed']} | {c['failed']} | {c['error']} | {c['skipped']} |")
    lines.append(f"| **Total** | **{totals['passed']}** | **{totals['failed']}** | "
                 f"**{totals['error']}** | **{totals['skipped']}** |")
    not_passed = [r for r in rows if r[2] != "passed"]
    if not_passed:
        lines += ["", "## Tests that did not pass", "", "| Test | Result | Reason |", "|---|---|---|"]
        for file, name, outcome, msg in not_passed:
            lines.append(f"| {file}::{name} | {outcome} | {msg.replace('|', '/')} |")
    lines += ["", "## Every test", "", "| Test | Result |", "|---|---|"]
    lines += [f"| {file}::{name} | {outcome} |" for file, name, outcome, _ in rows]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suites", nargs="*", default=DEFAULT_SUITES)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "test-results")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now().astimezone()
    stem = f"{started:%Y-%m-%d_%H%M}_{platform.node() or 'machine'}"
    xml = args.out_dir / f"{stem}.xml"
    t0 = dt.datetime.now()
    code = subprocess.call([sys.executable, "-m", "pytest", *args.suites, f"--junitxml={xml}",
                            "-o", "junit_family=xunit1", "-rA", "-q", *extra], cwd=ROOT)
    seconds = (dt.datetime.now() - t0).total_seconds()
    if not xml.exists():
        print("pytest did not produce results", file=sys.stderr)
        return code or 1
    out = args.out_dir / f"{stem}.md"
    write_summary(out, started, seconds, args.suites, parse_junit(xml))
    print(f"\nSummary written to {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
