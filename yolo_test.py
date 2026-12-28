"""Test the fine-tuned int8 person detector.

  python yolo_test.py             live webcam (press q to quit)
  python yolo_test.py photos      every JPEG/PNG in the folder "photos"

Put best_int8.tflite in the same folder as this script.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

THRESHOLD = 0.25
HOLD_S = 20       # continuous empty time before the loads switch off
PERIOD_S = 1.0    # one detection per second
HERE = Path(__file__).parent

model = Interpreter(model_path=str(HERE / "best_int8.tflite"), num_threads=4)
model.allocate_tensors()
inp = model.get_input_details()[0]
out = model.get_output_details()[0]
channels_first = inp["shape"][1] == 3
SIZE = int(inp["shape"][2])


def detect(frame):
    """Return a list of (score, x1, y1, x2, y2) for the people in a BGR frame."""
    h, w = frame.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)   # pad, don't stretch
    canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh))

    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    if channels_first:
        x = x.transpose(2, 0, 1)
    x = x[None]
    if inp["dtype"] != np.float32:
        scale, zero = inp["quantization"]
        info = np.iinfo(inp["dtype"])
        x = np.clip(np.round(x / scale + zero), info.min, info.max)
    model.set_tensor(inp["index"], x.astype(inp["dtype"]))
    model.invoke()

    y = model.get_tensor(out["index"])[0]
    if out["dtype"] != np.float32:
        scale, zero = out["quantization"]
        y = (y.astype(np.float32) - zero) * scale

    # Rows of y: centre x, centre y, width, height, person score
    keep = y[4] >= THRESHOLD
    boxes, scores = [], []
    for cx, cy, bw, bh, score in y[:5, keep].T:
        boxes.append([float((cx - bw / 2) * SIZE - left) / r,
                      float((cy - bh / 2) * SIZE - top) / r,
                      float(bw * SIZE) / r, float(bh * SIZE) / r])
        scores.append(float(score))
    kept = cv2.dnn.NMSBoxes(boxes, scores, THRESHOLD, 0.7)
    return [(scores[i], int(boxes[i][0]), int(boxes[i][1]),
             int(boxes[i][0] + boxes[i][2]), int(boxes[i][1] + boxes[i][3]))
            for i in np.array(kept).flatten()]


def draw(frame, people):
    t = max(2, frame.shape[1] // 400)
    for score, x1, y1, x2, y2 in people:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), t)
        cv2.putText(frame, f"{score:.2f}", (x1, y1 + 12 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 3, (0, 255, 0), t)


def run_photos(folder):
    files = sorted(p for p in folder.rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"No JPEG or PNG files found in {folder}")
    results = HERE / "results_yolo"
    results.mkdir(exist_ok=True)
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"Skipped (could not read): {path}")
            continue
        start = time.perf_counter()
        people = detect(frame)
        ms = (time.perf_counter() - start) * 1000
        draw(frame, people)
        name = path.relative_to(folder)
        cv2.imwrite(str(results / "_".join(name.parts)), frame)
        print(f"{name}: present={int(bool(people))} count={len(people)} time={ms:.0f}ms")


def run_webcam():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam. Close other apps using it.")
    people, last_run, last_seen = [], 0.0, time.monotonic()
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        now = time.monotonic()
        if now - last_run >= PERIOD_S:
            last_run = now
            people = detect(frame)
            if people:
                last_seen = now
            print(f"present={int(bool(people))} count={len(people)}")
        remaining = max(0.0, HOLD_S - (now - last_seen))
        draw(frame, people)
        status = f"LOADS ON ({remaining:.0f}s hold)" if remaining else "LOADS OFF"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if remaining else (0, 0, 255), 2)
        cv2.imshow("Occupancy test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


if len(sys.argv) == 1:
    run_webcam()
elif Path(sys.argv[1]).is_dir():
    run_photos(Path(sys.argv[1]))
else:
    raise SystemExit("Usage: python yolo_test.py [folder of photos]")
