"""Record landmark clips. Run from the project root: python -m training.record

Saves training/data/<label>/<session>_<n>.npy, shape (30, 21, 3)."""
import string
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import handTracker as ht
from main import draw_hands

FRAMES = 30
MAX_MISSING = 5
COUNTDOWN = 1.0  # seconds to get your hand in place after pressing a key
LABELS = [*string.ascii_lowercase, "nothing"]
DATA = Path(__file__).with_name("data")
ESC, SPACE = 27, 32


def hand_points(result):
    """21 raw (x, y, z) points, or NaN if no hand was seen."""
    # shortcut: uses the first hand found, pick by handedness if two-handed signs are added
    if not result.hand_landmarks:
        return np.full((21, 3), np.nan, dtype=np.float32)
    return np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], dtype=np.float32)


def is_usable(label, clip):
    """Letters need a visible hand; "nothing" may be an empty view."""
    missing = np.isnan(clip).any(axis=(1, 2)).sum()
    return label == "nothing" or missing <= MAX_MISSING


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam")

    session = time.strftime("%Y%m%d-%H%M%S")
    saved = 0
    label = None  # what is being recorded, None when idle
    clip = []
    start = 0.0
    last_result = None
    message = "Press a letter, or space for nothing"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lost the webcam feed.")
                break

            imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
            ht.hands.detect_async(image, int(time.monotonic() * 1000))

            # Results arrive in the background, so only use each one once.
            result = ht.latest_result
            is_new = result is not last_result
            last_result = result
            if result:
                draw_hands(frame, result)

            if label:
                if time.monotonic() < start:
                    message = f"{label}: get ready"
                else:
                    if is_new:
                        clip.append(hand_points(result))
                    message = f"{label}: RECORDING {len(clip)}/{FRAMES}"

                if len(clip) == FRAMES:
                    clip = np.stack(clip)
                    if is_usable(label, clip):
                        folder = DATA / label
                        folder.mkdir(parents=True, exist_ok=True)
                        path = folder / f"{session}_{saved:04}.npy"
                        np.save(path, clip)
                        saved += 1
                        message = f"{label}: saved, {len(list(folder.glob('*.npy')))} total"
                        print(path)
                    else:
                        message = f"{label}: hand lost, NOT saved, try again"
                    label = None

            view = cv2.flip(frame, 1)
            cv2.putText(view, message, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Record ASL clips (Esc to quit)", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ESC:
                break
            pressed = "nothing" if key == SPACE else chr(key).lower()
            if label is None and pressed in LABELS:
                label, clip, start = pressed, [], time.monotonic() + COUNTDOWN
    finally:
        ht.hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
