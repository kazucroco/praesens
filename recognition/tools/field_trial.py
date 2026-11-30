"""Field trials with the real model and camera: recognition accuracy,
unregistered people, false matches and identification time, measured against
the requirements:

    NFR-01  registered guests identified within 1000 ms of entering the stream (p95)
    NFR-02  confident matches ("match") have a true positive rate of 85% or more

Run the recognition server's own engine directly (stop the server first; only
one process can hold the webcam).

1. Enroll the volunteers. Either a folder with enrolled/<guest_id>/*.jpg, or
   the guests already in the main API (--from-api, uses PRAESENS_API_URL):

2. Record passes. For each pass the person stands out of view, you press
   Enter, and they walk in. The pass ends at the first confident match or after
   --timeout seconds. Use --expect unknown for people who are not enrolled.

    python tools/field_trial.py run --enrolled trials/enrolled --env lobby --expect 3 --passes 5
    python tools/field_trial.py run --enrolled trials/enrolled --env lobby --expect unknown --passes 5
    python tools/field_trial.py run --from-api --env hallway --source walk-in.mp4 --expect 3

   Every pass is appended to trial-results.csv (or --results).

3. Summarize:

    python tools/field_trial.py report trial-results.csv > trial-report.md

Identification time is measured from the capture of the first frame in which
the person's face is detected to the moment the notification is fired, so it
includes detection, embedding, matching and the confirm_frames wait.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import platform
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from praesens_face import EnrollmentError, FaceEngine, GuestEvent, Settings  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_TAR = 0.85
TARGET_P95_MS = 1000.0
FIELDS = ["timestamp", "environment", "pass", "expected", "outcome", "notified_guest", "notified_status",
          "notified_score", "best_expected_score", "best_other_guest", "best_other_score",
          "identification_ms", "frames_processed", "median_recognition_ms", "match_threshold",
          "review_threshold", "confirm_frames", "source", "machine"]


# --- enrollment ---------------------------------------------------------------

def enroll_from_folder(engine: FaceEngine, folder: Path) -> None:
    for gdir in sorted(p for p in folder.iterdir() if p.is_dir()):
        photos = [p.read_bytes() for p in sorted(gdir.iterdir()) if p.suffix.lower() in IMG_EXT]
        try:
            n = engine.enroll(gdir.name, photos)
            print(f"enrolled {gdir.name}: {n} photo(s)")
        except EnrollmentError as e:
            print(f"SKIPPED {gdir.name}: {e}")


def enroll_from_api(engine: FaceEngine) -> None:
    from praesens_face.api_sync import ApiClient
    api = ApiClient(engine.settings.api_url, engine.settings.photo_root)
    guests, errors = api.guests_with_photos()
    errors.update(engine.rebuild(guests))
    print(f"enrolled {len(engine.gallery.guests())} guest(s) from {api.api_url}")
    for gid, err in errors.items():
        print(f"SKIPPED {gid}: {err}")


# --- one pass -----------------------------------------------------------------

class LatestFrame:
    """Reads the source on a thread and keeps only the newest frame and its
    capture time, like the server's CameraWorker."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera source {source!r}")
        self.is_file = isinstance(source, str)
        self.delay = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0
        self.frame, self.t, self.seq = None, 0.0, 0
        self.ended = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                self.ended = True
                break
            with self._lock:
                self.frame, self.t, self.seq = frame, t, self.seq + 1
            if self.delay:
                self._stop.wait(self.delay)

    def latest(self):
        with self._lock:
            return self.frame, self.t, self.seq

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


def run_pass(engine: FaceEngine, frames: LatestFrame, expected: str, timeout: float) -> dict:
    # Start every pass fresh: no cooldown, streak or presence left over.
    for g in engine.gallery.guests():
        engine._forget(g)
    events: list[tuple[float, GuestEvent]] = []
    listener = lambda e: events.append((time.perf_counter(), e))  # noqa: E731
    engine._listeners.append(listener)

    first_face_t = None
    best_expected, best_other, best_other_id = -1.0, -1.0, ""
    rec_ms: list[float] = []
    last_seq = -1
    end = time.perf_counter() + timeout
    try:
        while time.perf_counter() < end and not any(e.status == "match" for _, e in events):
            frame, t_capture, seq = frames.latest()
            if frame is None or seq == last_seq:
                if frames.ended:
                    break
                time.sleep(0.002)
                continue
            last_seq = seq
            t0 = time.perf_counter()
            results = engine.process_frame(frame)
            rec_ms.append((time.perf_counter() - t0) * 1000)
            if results and first_face_t is None:
                first_face_t = t_capture
            for r in results:
                if r.guest_id is None:
                    continue
                if r.guest_id == expected:
                    best_expected = max(best_expected, r.score)
                elif r.score > best_other:
                    best_other, best_other_id = r.score, r.guest_id
    finally:
        engine._listeners.remove(listener)

    match_events = [(t, e) for t, e in events if e.status == "match"]
    t_event, ev = match_events[0] if match_events else (None, None)
    if expected == "unknown":
        outcome = "false_match" if ev else "correct_reject"
    elif ev is not None:
        outcome = "match" if ev.guest_id == expected else "false_match"
    elif any(e.guest_id == expected for _, e in events):
        t_event, ev = next((t, e) for t, e in events if e.guest_id == expected)
        outcome = "review"
    else:
        outcome = "miss" if first_face_t else "no_face"
    ident_ms = (t_event - first_face_t) * 1000 if ev and first_face_t else None
    s = engine.settings
    return {
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "expected": expected,
        "outcome": outcome,
        "notified_guest": ev.guest_id if ev else "",
        "notified_status": ev.status if ev else "",
        "notified_score": f"{ev.score:.4f}" if ev else "",
        "best_expected_score": f"{best_expected:.4f}" if expected != "unknown" else "",
        "best_other_guest": best_other_id,
        "best_other_score": f"{best_other:.4f}" if best_other_id else "",
        "identification_ms": f"{ident_ms:.1f}" if ident_ms is not None else "",
        "frames_processed": len(rec_ms),
        "median_recognition_ms": f"{statistics.median(rec_ms):.1f}" if rec_ms else "",
        "match_threshold": s.match_threshold,
        "review_threshold": s.review_threshold,
        "confirm_frames": s.confirm_frames,
        "machine": platform.node(),
    }


def cmd_run(args) -> None:
    overrides = {"camera_autostart": False}
    if args.cpu:
        overrides["ctx_id"] = -1
    engine = FaceEngine(Settings.from_env(**overrides))
    print("loading model...")
    engine.embedder  # noqa: B018 - load now, not during the first pass
    if args.from_api:
        enroll_from_api(engine)
    else:
        enroll_from_folder(engine, args.enrolled)
    if args.expect != "unknown" and args.expect not in engine.gallery:
        raise SystemExit(f"guest {args.expect!r} is not enrolled")

    src = args.source if args.source is not None else engine.settings.camera_source
    source = int(src) if str(src).isdigit() else src
    is_file = isinstance(source, str)
    frames = None if is_file else LatestFrame(source)
    new_file = not args.results.exists()
    try:
        with open(args.results, "a", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS)
            if new_file:
                w.writeheader()
            for i in range(1, args.passes + 1):
                if is_file:  # a recorded walk-in: replay it from the start each pass
                    frames = LatestFrame(source)
                else:
                    input(f"\npass {i}/{args.passes}, expecting {args.expect}: person out of view, "
                          f"press Enter, then walk in... ")
                try:
                    row = run_pass(engine, frames, args.expect, args.timeout)
                finally:
                    if is_file:
                        frames.close()
                row.update({"environment": args.env, "pass": i, "source": str(src)})
                w.writerow(row)
                fh.flush()
                print(f"  {row['outcome']}: notified={row['notified_guest'] or '-'} "
                      f"score={row['notified_score'] or '-'} time={row['identification_ms'] or '-'} ms")
    finally:
        if frames is not None and not is_file:
            frames.close()
    print(f"\nappended to {args.results}")


# --- report -------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (95% CI {100 * lo:.0f}-{100 * hi:.0f}%)"


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summarize(rows: list[dict], title: str) -> list[str]:
    enrolled = [r for r in rows if r["expected"] != "unknown"]
    unknown = [r for r in rows if r["expected"] == "unknown"]
    matches = sum(r["outcome"] == "match" for r in enrolled)
    reviews = sum(r["outcome"] == "review" for r in enrolled)
    wrong = sum(r["outcome"] == "false_match" for r in enrolled)
    misses = sum(r["outcome"] in ("miss", "no_face") for r in enrolled)
    false_accepts = sum(r["outcome"] == "false_match" for r in unknown)
    false_matches = sum(r["outcome"] == "false_match" for r in rows)
    times = [float(r["identification_ms"]) for r in enrolled
             if r["outcome"] == "match" and r["identification_ms"]]
    rec = [float(r["median_recognition_ms"]) for r in rows if r["median_recognition_ms"]]

    lines = [f"### {title}", "", "| Measure | Result |", "|---|---|"]
    lines.append(f"| Passes | {len(rows)} ({len(enrolled)} enrolled, {len(unknown)} unregistered) |")
    lines.append(f"| True positive rate (correct \"match\") | {pct(matches, len(enrolled))} |")
    lines.append(f"| Flagged for review instead | {reviews} |")
    lines.append(f"| Not recognized in time | {misses} |")
    lines.append(f"| Enrolled guest matched as someone else | {wrong} |")
    lines.append(f"| Unregistered people correctly ignored | {pct(len(unknown) - false_accepts, len(unknown))} |")
    lines.append(f"| False matches, all passes | {pct(false_matches, len(rows))} |")
    if times:
        lines.append(f"| Identification time, median / p95 / max | {statistics.median(times):.0f} / "
                     f"{percentile(times, 0.95):.0f} / {max(times):.0f} ms |")
    if rec:
        lines.append(f"| Recognition time per frame, median | {statistics.median(rec):.0f} ms |")
    tar_ok = enrolled and matches / len(enrolled) >= TARGET_TAR
    lat_ok = times and percentile(times, 0.95) <= TARGET_P95_MS
    lines.append(f"| NFR-02 (TPR >= {TARGET_TAR:.0%}) | {'PASS' if tar_ok else 'FAIL' if enrolled else 'n/a'} |")
    lines.append(f"| NFR-01 (p95 <= {TARGET_P95_MS:.0f} ms) | {'PASS' if lat_ok else 'FAIL' if times else 'n/a'} |")
    return lines + [""]


def cmd_report(args) -> None:
    rows = []
    for path in args.csv:
        with open(path, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("no passes recorded")
    first, last = min(r["timestamp"] for r in rows), max(r["timestamp"] for r in rows)
    s = rows[-1]
    out = ["# Field trial results", "",
           f"- Trials: {first} to {last}",
           f"- Machines: {', '.join(sorted({r['machine'] for r in rows}))}",
           f"- Settings: match_threshold {s['match_threshold']}, review_threshold {s['review_threshold']}, "
           f"confirm_frames {s['confirm_frames']}",
           f"- Guests trialled: {len({r['expected'] for r in rows if r['expected'] != 'unknown'})}, "
           f"environments: {', '.join(sorted({r['environment'] for r in rows}))}", ""]
    out += summarize(rows, "All environments")
    envs = sorted({r["environment"] for r in rows})
    if len(envs) > 1:
        for env in envs:
            out += summarize([r for r in rows if r["environment"] == env], f"Environment: {env}")
    out += ["Identification time is from the first frame with the face detected to the notification.",
            "Confidence intervals are Wilson 95% intervals."]
    print("\n".join(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="record passes")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--enrolled", type=Path, help="folder of enrolled/<guest_id>/*.jpg")
    g.add_argument("--from-api", action="store_true", help="enroll every guest from the main API")
    r.add_argument("--expect", required=True, help="guest id walking in, or 'unknown'")
    r.add_argument("--env", default="default", help="environment label, e.g. lobby")
    r.add_argument("--passes", type=int, default=5)
    r.add_argument("--timeout", type=float, default=10.0, help="seconds per pass")
    r.add_argument("--source", help="camera index or video file (default PRAESENS_CAMERA_SOURCE)")
    r.add_argument("--results", type=Path, default=Path("trial-results.csv"))
    r.add_argument("--cpu", action="store_true", help="run the model on CPU")
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="summarize recorded passes")
    p.add_argument("csv", nargs="+", type=Path)
    p.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
