"""tools/field_trial.py with the fake embedder and a video file, so the pass
logic and the report can be checked without volunteers or the real model."""

import csv
import sys

import pytest
from conftest import ALICE, BOB, RECOGNITION_DIR, STRANGER, FakeEmbedder, face, near
from test_camera import make_video

from praesens_face import FaceEngine, Settings

sys.path.insert(0, str(RECOGNITION_DIR / "tools"))
import field_trial  # noqa: E402


@pytest.fixture
def engine():
    emb = FakeEmbedder()
    s = Settings(confirm_frames=2, camera_autostart=False, match_threshold=0.5, review_threshold=0.35)
    eng = FaceEngine(s, embedder=emb)
    eng.enroll("alice", [emb.scene(1, [face(ALICE)])])
    eng.enroll("bob", [emb.scene(2, [face(BOB)])])
    return eng, emb


def run(engine, tmp_path, expected, faces, timeout=3.0):
    eng, emb = engine
    emb.default = faces
    frames = field_trial.LatestFrame(str(make_video(tmp_path / "walk.avi", frames=60)))
    try:
        return field_trial.run_pass(eng, frames, expected, timeout)
    finally:
        frames.close()


def test_enrolled_guest_is_matched_with_a_time(engine, tmp_path):
    row = run(engine, tmp_path, "alice", [face(near(ALICE, 0.8))])
    assert row["outcome"] == "match" and row["notified_guest"] == "alice"
    assert float(row["identification_ms"]) > 0  # two frames because confirm_frames=2
    assert float(row["best_expected_score"]) == pytest.approx(0.8, abs=1e-3)


def test_unregistered_person_is_ignored(engine, tmp_path):
    row = run(engine, tmp_path, "unknown", [face(STRANGER)], timeout=0.5)
    assert row["outcome"] == "correct_reject" and row["notified_guest"] == ""


def test_unregistered_person_matched_is_a_false_match(engine, tmp_path):
    row = run(engine, tmp_path, "unknown", [face(near(BOB, 0.9))])
    assert row["outcome"] == "false_match" and row["notified_guest"] == "bob"


def test_wrong_guest_and_review_and_miss(engine, tmp_path):
    assert run(engine, tmp_path, "alice", [face(near(BOB, 0.9))])["outcome"] == "false_match"
    assert run(engine, tmp_path, "alice", [face(near(ALICE, 0.4))], timeout=0.5)["outcome"] == "review"
    assert run(engine, tmp_path, "alice", [face(STRANGER)], timeout=0.5)["outcome"] == "miss"
    assert run(engine, tmp_path, "alice", [], timeout=0.5)["outcome"] == "no_face"


def test_report(tmp_path, capsys):
    path = tmp_path / "trials.csv"
    base = {f: "" for f in field_trial.FIELDS}
    base.update(machine="pc", match_threshold=0.45, review_threshold=0.35, confirm_frames=2,
                median_recognition_ms="40", timestamp="2026-11-28T10:00:00+09:00")
    rows = ([{**base, "environment": "lobby", "expected": "1", "outcome": "match",
              "identification_ms": str(300 + i * 10)} for i in range(9)]
            + [{**base, "environment": "hallway", "expected": "1", "outcome": "miss"}]
            + [{**base, "environment": "lobby", "expected": "unknown", "outcome": "correct_reject"}] * 4
            + [{**base, "environment": "lobby", "expected": "unknown", "outcome": "false_match"}])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, field_trial.FIELDS)
        w.writeheader()
        w.writerows(rows)
    sys.argv = ["field_trial.py", "report", str(path)]
    field_trial.main()
    out = capsys.readouterr().out
    assert "9/10 = 90.0%" in out  # true positive rate
    assert "4/5 = 80.0%" in out  # unregistered people ignored
    assert "| NFR-02 (TPR >= 85%) | PASS |" in out
    assert "| NFR-01 (p95 <= 1000 ms) | PASS |" in out
    assert "Environment: hallway" in out and "Environment: lobby" in out
