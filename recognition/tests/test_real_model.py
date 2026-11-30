"""End-to-end check with the real buffalo_l model on InsightFace's sample photo.

Downloads the model (~280 MB) on first run. Skipped if insightface isn't installed.
Run with: pytest tests/test_real_model.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

insightface = pytest.importorskip("insightface")

from praesens_face import FaceEngine, Settings  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    return FaceEngine(Settings(ctx_id=-1, confirm_frames=1))


def test_enroll_from_crop_then_find_in_group_photo(engine):
    from insightface.data import get_image

    group = get_image("t1")  # six people
    faces = engine.embedder.detect(group)
    assert len(faces) == 6

    # Enroll person 0 from a crop around their face, as staff would upload.
    x1, y1, x2, y2 = faces[0].bbox
    pad = (x2 - x1) // 2
    h, w = group.shape[:2]
    crop = group[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)].copy()
    engine.enroll("guest-0", [crop])

    results = engine.identify(group)
    matched = [r for r in results if r.status == "match"]
    assert len(matched) == 1 and matched[0].guest_id == "guest-0"
    others = sorted((r.score for r in results if r.status != "match"), reverse=True)
    print("self score:", round(matched[0].score, 3), "best stranger score:", round(others[0], 3))
    assert others[0] < engine.settings.review_threshold


def test_identification_time_on_group_photo(engine):
    """NFR-01 budget check for the model alone: detect, embed and match all
    six faces in the sample photo, well under the 1000 ms end-to-end target.
    (tools/field_trial.py measures the full camera-to-notification time.)"""
    import time

    from insightface.data import get_image

    group = get_image("t1")
    engine.identify(group)  # warm-up
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        engine.identify(group)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(f"identify on 6 faces: median {times[5]:.0f} ms, max {times[-1]:.0f} ms")
    assert times[-1] < 1000
