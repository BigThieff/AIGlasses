import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import List, Tuple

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

from src.calibration.sample import CalibrationSample


CALIBRATION_POINTS: List[Tuple[float, float]] = [
    (0.5, 0.5),
    (0.2, 0.2),
    (0.8, 0.2),
    (0.2, 0.8),
    (0.8, 0.8),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture calibration samples")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--output", type=str, default="data/calibration/calibration_samples.jsonl", help="Output JSONL file")
    parser.add_argument("--settle-time", type=float, default=1.0, help="Seconds to wait before recording each point")
    parser.add_argument("--sample-time", type=float, default=1.5, help="Seconds to record samples for each point")
    parser.add_argument("--pause-time", type=float, default=0.5, help="Seconds to pause between calibration points")
    parser.add_argument("--experiment-id", type=str, default=None, help="Optional experiment identifier")
    return parser.parse_args()


def draw_target(frame, target_x: float, target_y: float) -> None:
    height, width = frame.shape[:2]
    center = (int(target_x * width), int(target_y * height))
    cv2.circle(frame, center, 18, (0, 255, 255), -1)
    cv2.circle(frame, center, 28, (0, 128, 255), 2)


def write_sample(handle, sample: dict) -> None:
    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
    handle.flush()


def build_manifest(
    experiment_id: str,
    started_at: float,
    finished_at: float,
    sample_count: int,
    point_counts: Counter,
    point_phases: defaultdict,
    settle_time: float,
    sample_time: float,
    pause_time: float,
    output_path: Path,
) -> dict:
    return {
        "experiment_id": experiment_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "sample_count": sample_count,
        "point_counts": dict(point_counts),
        "phase_counts": dict(point_phases),
        "settle_time": settle_time,
        "sample_time": sample_time,
        "pause_time": pause_time,
        "output": str(output_path),
    }


def write_manifest(manifest_path: Path, manifest: dict) -> None:
    with manifest_path.open("w", encoding="utf-8") as manifest_handle:
        json.dump(manifest, manifest_handle, indent=2, ensure_ascii=False)
        manifest_handle.write("\n")


def now_timestamp() -> float:
    return time.time()


def main() -> None:
    args = parse_args()
    if not request_camera_session(
        prompt_title="Calibration Capture",
        prompt_message="Allow temporary camera access for calibration capture?",
    ):
        print("Camera access was not approved.")
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output_path.with_suffix(".manifest.json")

    capture = cv2.VideoCapture(args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    if mp is None:
        raise RuntimeError("mediapipe is not installed. Install requirements.txt first.")

    experiment_id = args.experiment_id or time.strftime("calibration-%Y%m%d-%H%M%S")
    point_counts = Counter()
    point_phases = defaultdict(int)
    sample_count = 0
    experiment_started_at = now_timestamp()

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    with output_path.open("a", encoding="utf-8") as handle:
        for index, (target_x, target_y) in enumerate(CALIBRATION_POINTS, start=1):
            point_start = now_timestamp()
            settle_until = point_start + args.settle_time
            sample_until = settle_until + args.sample_time

            while now_timestamp() < sample_until:
                success, frame = capture.read()
                if not success:
                    continue

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(rgb_frame)

                face_detected = bool(results.multi_face_landmarks)
                landmark_count = 0
                iris_left_x = None
                iris_left_y = None
                iris_right_x = None
                iris_right_y = None

                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    landmark_count = len(face_landmarks.landmark)
                    image_height, image_width = frame.shape[:2]

                    left_iris_indices = [474, 475, 476, 477]
                    right_iris_indices = [469, 470, 471, 472]

                    def average_landmarks(indices: List[int]):
                        points = [face_landmarks.landmark[i] for i in indices if i < len(face_landmarks.landmark)]
                        if not points:
                            return None, None
                        x = sum(point.x for point in points) / len(points)
                        y = sum(point.y for point in points) / len(points)
                        return x * image_width, y * image_height

                    iris_left_x, iris_left_y = average_landmarks(left_iris_indices)
                    iris_right_x, iris_right_y = average_landmarks(right_iris_indices)

                draw_target(frame, target_x, target_y)
                current_time = now_timestamp()
                if current_time < settle_until:
                    phase = "settle"
                    remaining = settle_until - current_time
                else:
                    phase = "sample"
                    remaining = sample_until - current_time

                cv2.putText(
                    frame,
                    f"Point {index}/{len(CALIBRATION_POINTS)}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Phase: {phase}  Remaining: {max(0.0, remaining):.1f}s",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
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
                cv2.imshow("Calibration Capture", frame)

                if current_time >= settle_until:
                    sample = CalibrationSample(
                        experiment_id=experiment_id,
                        point_index=index,
                        point_phase=phase,
                        timestamp=current_time,
                        target_x=target_x,
                        target_y=target_y,
                        face_detected=face_detected,
                        landmark_count=landmark_count,
                        image_width=int(frame.shape[1]),
                        image_height=int(frame.shape[0]),
                        iris_left_x=iris_left_x,
                        iris_left_y=iris_left_y,
                        iris_right_x=iris_right_x,
                        iris_right_y=iris_right_y,
                    )
                    write_sample(handle, sample.to_dict())
                    sample_count += 1
                    point_counts[index] += 1
                    point_phases[phase] += 1

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    manifest = build_manifest(
                        experiment_id=experiment_id,
                        started_at=experiment_started_at,
                        finished_at=now_timestamp(),
                        sample_count=sample_count,
                        point_counts=point_counts,
                        point_phases=point_phases,
                        settle_time=args.settle_time,
                        sample_time=args.sample_time,
                        pause_time=args.pause_time,
                        output_path=output_path,
                    )
                    write_manifest(manifest_path, manifest)
                    capture.release()
                    cv2.destroyAllWindows()
                    face_mesh.close()
                    return

            if args.pause_time > 0 and index < len(CALIBRATION_POINTS):
                pause_until = now_timestamp() + args.pause_time
                while now_timestamp() < pause_until:
                    success, frame = capture.read()
                    if not success:
                        continue
                    frame = cv2.flip(frame, 1)
                    draw_target(frame, target_x, target_y)
                    cv2.putText(
                        frame,
                        "Pause",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow("Calibration Capture", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        manifest = build_manifest(
                            experiment_id=experiment_id,
                            started_at=experiment_started_at,
                            finished_at=now_timestamp(),
                            sample_count=sample_count,
                            point_counts=point_counts,
                            point_phases=point_phases,
                            settle_time=args.settle_time,
                            sample_time=args.sample_time,
                            pause_time=args.pause_time,
                            output_path=output_path,
                        )
                        write_manifest(manifest_path, manifest)
                        capture.release()
                        cv2.destroyAllWindows()
                        face_mesh.close()
                        return

    manifest = build_manifest(
        experiment_id=experiment_id,
        started_at=experiment_started_at,
        finished_at=now_timestamp(),
        sample_count=sample_count,
        point_counts=point_counts,
        point_phases=point_phases,
        settle_time=args.settle_time,
        sample_time=args.sample_time,
        pause_time=args.pause_time,
        output_path=output_path,
    )
    write_manifest(manifest_path, manifest)

    capture.release()
    cv2.destroyAllWindows()
    face_mesh.close()


if __name__ == "__main__":
    main()
