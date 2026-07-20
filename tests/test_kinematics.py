import numpy as np

from src.analysis.kinematics import joint_angle, knee_angle
from src.pose_estimation.detector import KEYPOINT_NAMES


def _make_keypoints(overrides: dict) -> np.ndarray:
    keypoints = np.zeros((17, 3))
    for name, (x, y) in overrides.items():
        idx = KEYPOINT_NAMES.index(name)
        keypoints[idx] = [x, y, 1.0]
    return keypoints


def test_joint_angle_straight_line_is_180():
    keypoints = _make_keypoints({
        "right_hip": (0, 0),
        "right_knee": (0, 1),
        "right_ankle": (0, 2),
    })
    angle = joint_angle(keypoints, "right_hip", "right_knee", "right_ankle")
    assert abs(angle - 180.0) < 1e-6


def test_joint_angle_right_angle_is_90():
    keypoints = _make_keypoints({
        "right_hip": (1, 0),
        "right_knee": (0, 0),
        "right_ankle": (0, 1),
    })
    angle = joint_angle(keypoints, "right_hip", "right_knee", "right_ankle")
    assert abs(angle - 90.0) < 1e-6


def test_knee_angle_wrapper_matches_joint_angle():
    keypoints = _make_keypoints({
        "left_hip": (0, 0),
        "left_knee": (0, 1),
        "left_ankle": (1, 1),
    })
    assert abs(knee_angle(keypoints, "left") - 90.0) < 1e-6
