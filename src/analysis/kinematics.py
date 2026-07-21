"""Joint angle and kinematic feature extraction from pose sequences."""
from __future__ import annotations

import numpy as np

from src.pose_estimation.detector import KEYPOINT_NAMES

_NAME_TO_IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}


def _pt(keypoints: np.ndarray, name: str) -> np.ndarray:
    return keypoints[_NAME_TO_IDX[name], :2]


def joint_angle(keypoints: np.ndarray, a: str, b: str, c: str) -> float:
    """Angle at joint `b`, formed by points a-b-c, in degrees."""
    p_a, p_b, p_c = _pt(keypoints, a), _pt(keypoints, b), _pt(keypoints, c)
    v1 = p_a - p_b
    v2 = p_c - p_b
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product < 1e-8:
        return 0.0
    cos_angle = np.clip(np.dot(v1, v2) / norm_product, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


def knee_angle(keypoints: np.ndarray, side: str) -> float:
    return joint_angle(keypoints, f"{side}_hip", f"{side}_knee", f"{side}_ankle")


def hip_angle(keypoints: np.ndarray, side: str) -> float:
    other = "right" if side == "left" else "left"
    return joint_angle(keypoints, f"{side}_shoulder", f"{side}_hip", f"{side}_knee")


def ankle_speed(pose_sequence, side: str, fps: float) -> np.ndarray:
    """Frame-to-frame ankle speed (pixels/sec) — used to find the contact frame."""
    positions = np.array([_pt(f.keypoints, f"{side}_ankle") for f in pose_sequence.frames])
    velocities = np.diff(positions, axis=0) * fps
    speeds = np.linalg.norm(velocities, axis=1)
    return np.concatenate([[0.0], speeds])


def detect_contact_frame(pose_sequence, kicking_side: str, fps: float) -> int:
    """Heuristic: contact frame is the local speed peak of the kicking ankle."""
    speeds = ankle_speed(pose_sequence, kicking_side, fps)
    return int(np.argmax(speeds))
