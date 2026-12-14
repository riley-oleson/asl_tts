from pathlib import Path

import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None

def on_result(result, output_image: mp.Image, timestamp_ms: int):
    global latest_result
    latest_result = result

options = HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path = str(Path(__file__).with_name("hand_landmarker.task"))),
    running_mode = VisionRunningMode.LIVE_STREAM,
    num_hands = 2,
    result_callback = on_result)

hands = HandLandmarker.create_from_options(options)
