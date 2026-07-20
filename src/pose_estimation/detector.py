"""YOLOv8-Pose wrapper: turns video frames into per-frame keypoints."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# COCO-pose keypoint order used by Ultralytics YOLOv8-Pose.
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


@dataclass
class PoseFrame:
    frame_index: int
    timestamp_s: float
    keypoints: np.ndarray  # shape (17, 3): x, y, confidence
    confidence: float = 0.0


@dataclass
class PoseSequence:
    frames: list[PoseFrame] = field(default_factory=list)

    def as_array(self) -> np.ndarray:
        """Return shape (n_frames, 17, 3)."""
        return np.stack([f.keypoints for f in self.frames], axis=0)


class PoseDetector:
    """Thin wrapper around ultralytics YOLOv8-Pose.

    Kept separate from the video loop so the model can be swapped (e.g. a
    different YOLO size, or a future 3D pose model) without touching callers.
    """

    def __init__(self, weights_path: str = "models/yolov8n-pose.pt", confidence_threshold: float = 0.5):
        self.weights_path = weights_path
        self.confidence_threshold = confidence_threshold
        self._model = None

    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.weights_path)
        return self._model

    def detect(self, image: np.ndarray) -> np.ndarray | None:
        """Run pose detection on a single frame, return the highest-confidence
        person's (17, 3) keypoint array, or None if nobody detected above
        threshold.
        """
        model = self._load_model()
        results = model(image, verbose=False)[0]
        if results.keypoints is None or len(results.keypoints) == 0:
            return None

        boxes_conf = results.boxes.conf.cpu().numpy() if results.boxes is not None else None
        keypoints_data = results.keypoints.data.cpu().numpy()  # (n_people, 17, 3)

        if boxes_conf is not None and len(boxes_conf) > 0:
            best_idx = int(np.argmax(boxes_conf))
            if boxes_conf[best_idx] < self.confidence_threshold:
                return None
        else:
            best_idx = 0

        return keypoints_data[best_idx]

    def process_video_frames(self, frames) -> PoseSequence:
        sequence = PoseSequence()
        for frame in frames:
            keypoints = self.detect(frame.image)
            if keypoints is None:
                continue
            sequence.frames.append(
                PoseFrame(
                    frame_index=frame.index,
                    timestamp_s=frame.timestamp_s,
                    keypoints=keypoints,
                    confidence=float(np.mean(keypoints[:, 2])),
                )
            )
        return sequence
