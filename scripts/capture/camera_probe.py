import cv2
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT_STR = str(REPO_ROOT)
if REPO_ROOT_STR not in sys.path:
    sys.path.insert(0, REPO_ROOT_STR)

from scripts.utils.camera_prompt import request_camera_session


def probe_camera(index: int) -> dict:
    capture = cv2.VideoCapture(index)
    result = {
        "index": index,
        "opened": capture.isOpened(),
        "read": False,
        "saved": None,
    }

    if capture.isOpened():
        success, frame = capture.read()
        result["read"] = bool(success)
        if success:
            output_path = Path("data/demo") / f"camera_probe_{index}.jpg"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), frame)
            result["saved"] = str(output_path)

    capture.release()
    return result


def main() -> None:
    if not request_camera_session(
        prompt_title="Camera Probe",
        prompt_message="Allow temporary camera access for this probe run?",
    ):
        print("Camera access was not approved.")
        return

    reports = [probe_camera(index) for index in range(4)]
    for report in reports:
        print(report)


if __name__ == "__main__":
    main()
