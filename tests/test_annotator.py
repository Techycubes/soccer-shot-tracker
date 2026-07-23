import numpy as np

from src.pose_estimation.detector import KEYPOINT_NAMES
from src.video.annotator import SKELETON_EDGES, draw_skeleton


def test_skeleton_edges_reference_valid_keypoints():
    valid = set(KEYPOINT_NAMES)
    for a, b in SKELETON_EDGES:
        assert a in valid, f"unknown keypoint in edge: {a}"
        assert b in valid, f"unknown keypoint in edge: {b}"


def test_draw_skeleton_does_not_mutate_input():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    keypoints = np.zeros((17, 3))
    keypoints[KEYPOINT_NAMES.index("nose")] = [50, 50, 1.0]

    out = draw_skeleton(image, keypoints, confidence_threshold=0.5)

    assert out.shape == image.shape
    assert image.sum() == 0  # original untouched (copy semantics)
    assert out.sum() > 0  # a confident point got drawn


def test_draw_skeleton_skips_low_confidence():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    keypoints = np.zeros((17, 3))
    keypoints[KEYPOINT_NAMES.index("nose")] = [50, 50, 0.1]

    out = draw_skeleton(image, keypoints, confidence_threshold=0.5)

    assert out.sum() == 0  # below threshold → nothing drawn


def test_draw_skeleton_draws_edge_between_confident_points():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    keypoints = np.zeros((17, 3))
    keypoints[KEYPOINT_NAMES.index("left_hip")] = [30, 50, 1.0]
    keypoints[KEYPOINT_NAMES.index("left_knee")] = [30, 80, 1.0]

    out = draw_skeleton(image, keypoints, confidence_threshold=0.5)

    # the bone line should light up a pixel roughly midway between the joints
    assert out[65, 30].sum() > 0
