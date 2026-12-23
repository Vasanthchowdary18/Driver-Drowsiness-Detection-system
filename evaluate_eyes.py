"""Measure the local monitor's default closed-eye threshold on labeled stills."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import mediapipe as mp

from drowsiness_detection import mean_eye_ratio


def evaluate(manifest, threshold):
    counts = {"open": {"open": 0, "closed": 0, "untracked": 0},
              "closed": {"open": 0, "closed": 0, "untracked": 0}}
    seen = set()
    drivers = set()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"driver", "image", "label"}.issubset(rows.fieldnames or []):
            raise ValueError("CSV requires driver, image and label columns")
        with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                             max_num_faces=1) as mesh:
            for row in rows:
                label = row["label"].strip()
                driver = row["driver"].strip()
                path = (manifest.parent / row["image"]).resolve()
                if label not in counts or not driver or path in seen:
                    raise ValueError(f"Invalid label, missing driver, or duplicate image on row {rows.line_num}")
                seen.add(path)
                drivers.add(driver)
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError(f"Cannot read image on row {rows.line_num}: {path}")
                height, width = frame.shape[:2]
                faces = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).multi_face_landmarks
                prediction = "untracked"
                if faces:
                    ratio = mean_eye_ratio(faces[0].landmark, width, height)
                    if math.isfinite(ratio):
                        prediction = "closed" if ratio < threshold else "open"
                counts[label][prediction] += 1
    if any(sum(row.values()) == 0 for row in counts.values()):
        raise ValueError("Evaluation requires both open-eye and closed-eye examples")
    correct = sum(counts[label][label] for label in counts)
    missing = sum(row["untracked"] for row in counts.values())
    return {"images": len(seen), "drivers": len(drivers), "threshold": threshold,
            "confusion_by_label": counts, "tracking_coverage": 1 - missing / len(seen),
            "accuracy_including_untracked_as_errors": correct / len(seen),
            "closed_eye_recall": counts["closed"]["closed"] / sum(counts["closed"].values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    print(json.dumps(evaluate(parser.parse_args().manifest, 0.18), indent=2))
