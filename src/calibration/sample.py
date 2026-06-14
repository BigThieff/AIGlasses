from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


@dataclass
class CalibrationSample:
    experiment_id: str
    point_index: int
    point_phase: str
    timestamp: float
    target_x: float
    target_y: float
    face_detected: bool
    landmark_count: int
    image_width: int
    image_height: int
    iris_left_x: Optional[float] = None
    iris_left_y: Optional[float] = None
    iris_right_x: Optional[float] = None
    iris_right_y: Optional[float] = None
    face_bbox_x: Optional[float] = None
    face_bbox_y: Optional[float] = None
    face_bbox_width: Optional[float] = None
    face_bbox_height: Optional[float] = None
    head_pose_x: Optional[float] = None
    head_pose_y: Optional[float] = None
    head_pose_z: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
