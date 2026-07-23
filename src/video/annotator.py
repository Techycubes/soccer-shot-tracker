"""Draw pose skeletons onto frames and write debug overlay videos.

Used by M1 to produce a `data/processed/<clip>_annotated.mp4` so tracking
quality can be eyeballed frame by frame.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.pose_estimation.detector import KEYPOINT_NAMES

_NAME_TO_IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

# COCO-pose skeleton: pairs of keypoints connected by a bone.
SKELETON_EDGES: list[tuple[str, str]] = [
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

# BGR (OpenCV) colors.
_POINT_COLOR = (0, 255, 0)
_EDGE_COLOR = (255, 128, 0)


def draw_skeleton(
    image: np.ndarray,
    keypoints: np.ndarray,
    confidence_threshold: float = 0.5,
) -> np.ndarray:
    """Return a copy of `image` with the pose skeleton drawn on it.

    Points and edges whose keypoint confidence is below `confidence_threshold`
    are skipped, so a partially-occluded person still renders cleanly.
    """
    canvas = image.copy()
    for a, b in SKELETON_EDGES:
        ia, ib = _NAME_TO_IDX[a], _NAME_TO_IDX[b]
        if keypoints[ia, 2] < confidence_threshold or keypoints[ib, 2] < confidence_threshold:
            continue
        pa = (int(keypoints[ia, 0]), int(keypoints[ia, 1]))
        pb = (int(keypoints[ib, 0]), int(keypoints[ib, 1]))
        cv2.line(canvas, pa, pb, _EDGE_COLOR, 2)
    for idx in range(keypoints.shape[0]):
        if keypoints[idx, 2] < confidence_threshold:
            continue
        center = (int(keypoints[idx, 0]), int(keypoints[idx, 1]))
        cv2.circle(canvas, center, 3, _POINT_COLOR, -1)
    return canvas


def open_writer(path: str | Path, fps: float, frame_size: tuple[int, int]) -> cv2.VideoWriter:
    """Open an mp4 VideoWriter. `frame_size` is (width, height)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, float(fps), frame_size)
