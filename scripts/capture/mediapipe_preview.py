import argparse
import time
from pathlib import Path
from urllib.request import urlretrieve
import sys

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from scripts.utils.camera_prompt import request_camera_session

from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
    VisionTaskRunningMode,
)
from mediapipe.tasks.python.vision.face_landmarker import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    FaceLandmarksConnections,
)


MODEL_URL = "https://storage.googleapis.com/mediapipe-assets/face_landmarker.task"
MODEL_PATH = Path("models/face_landmarker.task")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MediaPipe eye tracking preview")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    return parser.parse_args()


def ensure_model() -> Path:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def draw_connections(frame, landmarks, connections, color, thickness=1):
    height, width = frame.shape[:2]
    for connection in connections:
        start = landmarks[connection.start]
        end = landmarks[connection.end]
        start_point = (int(start.x * width), int(start.y * height))
        end_point = (int(end.x * width), int(end.y * height))
        cv2.line(frame, start_point, end_point, color, thickness)


def draw_face_landmarks(frame, landmarks):
    height, width = frame.shape[:2]
    for landmark in landmarks:
        point = (int(landmark.x * width), int(landmark.y * height))
        cv2.circle(frame, point, 1, (0, 255, 0), -1)

    draw_connections(frame, landmarks, FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL, (255, 0, 0), 1)
    draw_connections(frame, landmarks, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE, (0, 255, 255), 1)
    draw_connections(frame, landmarks, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE, (0, 255, 255), 1)
    draw_connections(frame, landmarks, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS, (255, 0, 255), 2)
    draw_connections(frame, landmarks, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS, (255, 0, 255), 2)


def main() -> None:
    args = parse_args()
    if not request_camera_session(
        prompt_title="MediaPipe Preview",
        prompt_message="Allow temporary camera access for the MediaPipe preview run?",
    ):
        print("Camera access was not approved.")
        return

    model_path = ensure_model()
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionTaskRunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = FaceLandmarker.create_from_options(options)

    capture = cv2.VideoCapture(args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    previous_time = time.time()

    while True:
        success, frame = capture.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            draw_face_landmarks(frame, result.face_landmarks[0])

        current_time = time.time()
        fps = 1.0 / max(current_time - previous_time, 1e-6)
        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "MediaPipe Face Landmarker",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Press Q or ESC to quit",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("GoogleMediaPipe Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    landmarker.close()
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
