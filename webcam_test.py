"""Person detection on a laptop webcam, with a simulated 20 s hold timer.

Put detect.tflite in the same folder. Press q in the video window to quit.
"""
import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

THRESHOLD = 0.5   # minimum score to count as a person
HOLD_S = 20       # continuous empty time before the loads switch off
PERIOD_S = 1.0    # one detection per second, as planned for the Pi

model = Interpreter(model_path=str(Path(__file__).with_name("detect.tflite")))
model.allocate_tensors()
inp = model.get_input_details()[0]
out = model.get_output_details()


def detect_people(frame):
    """Return a list of (score, box) for each person in a BGR frame."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    small = cv2.resize(rgb, (300, 300))
    model.set_tensor(inp["index"], np.expand_dims(small, 0).astype(np.uint8))
    model.invoke()
    boxes, classes, scores = (model.get_tensor(out[i]["index"])[0] for i in range(3))
    return [(float(s), b) for b, c, s in zip(boxes, classes, scores)
            if int(c) == 0 and s >= THRESHOLD]


cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise SystemExit("Could not open the webcam. Close other apps using it, or try index 1.")

people = []
last_run = 0.0
last_seen = time.monotonic()

while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera read failed.")
        break

    now = time.monotonic()
    if now - last_run >= PERIOD_S:
        last_run = now
        people = detect_people(frame)
        if people:
            last_seen = now
        best = max((s for s, _ in people), default=0.0)
        print(f"present={int(bool(people))} count={len(people)} best={best:.2f}")

    remaining = max(0.0, HOLD_S - (now - last_seen))
    loads_on = remaining > 0

    h, w = frame.shape[:2]
    for score, (ymin, xmin, ymax, xmax) in people:
        p1 = (int(xmin * w), int(ymin * h))
        p2 = (int(xmax * w), int(ymax * h))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        cv2.putText(frame, f"{score:.2f}", (p1[0], p1[1] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    status = f"LOADS ON ({remaining:.0f}s hold)" if loads_on else "LOADS OFF"
    colour = (0, 255, 0) if loads_on else (0, 0, 255)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

    cv2.imshow("Occupancy test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()