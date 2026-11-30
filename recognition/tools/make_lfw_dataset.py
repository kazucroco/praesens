"""Build a tune_threshold.py dataset from Labeled Faces in the Wild (LFW).

This gives a repeatable accuracy number for the real model on many more
people than we can recruit: each of --guests people with several photos is
enrolled from one photo and probed with their others, and people with a single
photo are the "unregistered" probes. It complements, not replaces, the live
field trials (tools/field_trial.py), since LFW photos aren't webcam frames.

    pip install scikit-learn              # downloads LFW (~200 MB) on first run
    python tools/make_lfw_dataset.py lfw-dataset --guests 100
    python tools/tune_threshold.py lfw-dataset --far 0.01 --csv lfw-scores.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--guests", type=int, default=100, help="people to enroll")
    ap.add_argument("--probes", type=int, default=4, help="max probe photos per enrolled person")
    ap.add_argument("--unknown", type=int, default=500, help="photos of non-enrolled people")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from sklearn.datasets import fetch_lfw_people
    lfw = fetch_lfw_people(min_faces_per_person=0, color=True, resize=1.0, slice_=None)
    by_person = defaultdict(list)
    for img, target in zip(lfw.images, lfw.target):
        by_person[int(target)].append(img)

    rng = np.random.default_rng(args.seed)
    multi = [p for p, imgs in by_person.items() if len(imgs) >= 2]
    single = [p for p, imgs in by_person.items() if len(imgs) == 1]
    guests = rng.choice(multi, size=min(args.guests, len(multi)), replace=False)
    unknown = rng.choice(single, size=min(args.unknown, len(single)), replace=False)

    def save(img, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arr = img if img.max() > 1.5 else img * 255
        bgr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        # LFW crops are 250x250; pad so the detector sees the whole head.
        bgr = cv2.copyMakeBorder(bgr, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        cv2.imwrite(str(path), bgr)

    for p in guests:
        imgs = by_person[int(p)]
        gid = lfw.target_names[p].replace(" ", "_")
        save(imgs[0], args.out / "enrolled" / gid / "0.jpg")
        for i, img in enumerate(imgs[1:1 + args.probes], 1):
            save(img, args.out / "probes" / gid / f"{i}.jpg")
    for p in unknown:
        save(by_person[int(p)][0], args.out / "probes" / "unknown" / f"{lfw.target_names[p].replace(' ', '_')}.jpg")
    print(f"{len(guests)} enrolled people, {len(unknown)} unregistered people -> {args.out}")


if __name__ == "__main__":
    main()
