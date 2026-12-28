"""Run the person detector on a folder of photos.

Usage:  python image_test.py images

Photos in a subfolder named "people" or "empty" are also scored against that label.
Outputs go to results/: annotated copies and results.csv.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

THRESHOLD = 0.5   # minimum score to count as a person
HERE = Path(__file__).parent

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
    raise SystemExit("Usage: python image_test.py <folder of photos>")
folder = Path(sys.argv[1])
files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
if not files:
    raise SystemExit(f"No JPEG or PNG files found in {folder}")

model = Interpreter(model_path=str(HERE / "best_int8.tflite"))
model.allocate_tensors()
inp = model.get_input_details()[0]
out = model.get_output_details()

results = HERE / "results"
results.mkdir(exist_ok=True)
rows = []
totals = {"people": 0, "empty": 0}
errors = {"people": 0, "empty": 0}

for path in files:
    frame = cv2.imread(str(path))
    if frame is None:
        print(f"Skipped (could not read): {path}")
        continue
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (300, 300))
    model.set_tensor(inp["index"], np.expand_dims(small, 0))
    model.invoke()
    boxes, classes, scores = (model.get_tensor(out[i]["index"])[0] for i in range(3))

    person = [(float(s), b) for b, c, s in zip(boxes, classes, scores) if int(c) == 0]
    best = max((s for s, _ in person), default=0.0)
    found = [(s, b) for s, b in person if s >= THRESHOLD]
    present = bool(found)

    h, w = frame.shape[:2]
    thick = max(2, w // 400)
    for score, (ymin, xmin, ymax, xmax) in found:
        p1 = (int(xmin * w), int(ymin * h))
        p2 = (int(xmax * w), int(ymax * h))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), thick)
        cv2.putText(frame, f"{score:.2f}", (p1[0], p1[1] + 12 * thick),
                    cv2.FONT_HERSHEY_SIMPLEX, thick / 3, (0, 255, 0), thick)

    name = path.relative_to(folder)
    cv2.imwrite(str(results / "_".join(name.parts)), frame)

    label = path.parent.name.lower()
    correct = ""
    if label in totals:
        correct = int(present == (label == "people"))
        totals[label] += 1
        errors[label] += 1 - correct
    rows.append([str(name), int(present), len(found), f"{best:.2f}", correct])
    print(f"{name}: present={int(present)} count={len(found)} best={best:.2f}")

with open(results / "results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "present", "count", "best_score", "correct"])
    writer.writerows(rows)

if totals["people"]:
    print(f"False-empty rate: {errors['people']}/{totals['people']} "
          f"= {errors['people'] / totals['people']:.1%}")
if totals["empty"]:
    print(f"False-occupied rate: {errors['empty']}/{totals['empty']} "
          f"= {errors['empty'] / totals['empty']:.1%}")