import argparse
import time
from pathlib import Path
import sys

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from scripts.utils.camera_prompt import request_camera_session

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - runtime dependency guard
    mp = None

from src.tracking.baseline_mapping import build_feature_vector, load_linear_mapper
from src.filtering.one_euro import OneEuroFilter


LEFT_IRIS_INDICES = [474, 475, 476, 477]
RIGHT_IRIS_INDICES = [469, 470, 471, 472]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live gaze preview using the fitted baseline mapper")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--model", type=str, default="data/processed/linear_mapper.json", help="Path to fitted linear mapper")
    return parser.parse_args()


def average_landmarks(face_landmarks, indices):
    points = [face_landmarks.landmark[i] for i in indices if i < len(face_landmarks.landmark)]
    if not points:
        return None, None
    x = sum(point.x for point in points) / len(points)
    y = sum(point.y for point in points) / len(points)
    return x, y


def main() -> None:
    args = parse_args()
    if mp is None:
        raise RuntimeError("mediapipe is not installed. Install requirements.txt first.")

    if not request_camera_session(
        prompt_title="Live Gaze Preview",
        prompt_message="Allow temporary camera access for the live gaze preview?",
    ):
        print("Camera access was not approved.")
        return

    model_path = Path(args.model)
    mapper = load_linear_mapper(str(model_path))

    capture = cv2.VideoCapture(args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    x_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)
    y_filter = OneEuroFilter(min_cutoff=1.0, beta=0.01)

    while True:
        success, frame = capture.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        height, width = frame.shape[:2]
        predicted_x = None
        predicted_y = None
        filtered_x = None
        filtered_y = None
        timestamp = time.time()

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            iris_left_x, iris_left_y = average_landmarks(face_landmarks, LEFT_IRIS_INDICES)
            iris_right_x, iris_right_y = average_landmarks(face_landmarks, RIGHT_IRIS_INDICES)

            sample = {
                "iris_left_x": None if iris_left_x is None else iris_left_x * width,
                "iris_left_y": None if iris_left_y is None else iris_left_y * height,
                "iris_right_x": None if iris_right_x is None else iris_right_x * width,
                "iris_right_y": None if iris_right_y is None else iris_right_y * height,
                "face_bbox_x": None,
                "face_bbox_y": None,
                "face_bbox_width": None,
                "face_bbox_height": None,
                "head_pose_x": None,
                "head_pose_y": None,
                "head_pose_z": None,
            }

            features = build_feature_vector(sample)
            predicted_x, predicted_y = mapper.predict(features)
            filtered_x = x_filter.filter(predicted_x, timestamp)
            filtered_y = y_filter.filter(predicted_y, timestamp)

            for landmark in face_landmarks.landmark:
                cx = int(landmark.x * width)
                cy = int(landmark.y * height)
                cv2.circle(frame, (cx, cy), 1, (0, 255, 0), -1)

        if predicted_x is not None and predicted_y is not None:
            raw_point = (int(predicted_x * width), int(predicted_y * height))
            filtered_point = (int(filtered_x * width), int(filtered_y * height))

            cv2.circle(frame, raw_point, 8, (0, 255, 255), -1)
            cv2.circle(frame, filtered_point, 12, (0, 0, 255), -1)
            cv2.line(frame, raw_point, filtered_point, (255, 0, 0), 2)
            cv2.putText(
                frame,
                f"Raw: ({predicted_x:.2f}, {predicted_y:.2f})  Smooth: ({filtered_x:.2f}, {filtered_y:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            x_filter.reset()
            y_filter.reset()
            cv2.putText(
                frame,
                "No face detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.putText(frame, "Press Q or ESC to quit", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Live Gaze Preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    face_mesh.close()
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()