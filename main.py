import time

import cv2
import mediapipe as mp
import handTracker as ht

vision = mp.tasks.vision


def draw_hands(img, result):
    for landmarks in result.hand_landmarks:
        vision.drawing_utils.draw_landmarks(
            img,
            landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            vision.drawing_styles.get_default_hand_landmarks_style(),
            vision.drawing_styles.get_default_hand_connections_style())


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lost the webcam feed.")
                break

            imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=imgRGB)
            ht.hands.detect_async(image, int(time.monotonic() * 1000))

            # Draws hand overlay
            if ht.latest_result:
                draw_hands(frame, ht.latest_result)

            # Mirror only for display: detecting on a mirrored image swaps Left/Right.
            cv2.imshow("ASL hand tracking (q to quit)", cv2.flip(frame, 1))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        ht.hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
