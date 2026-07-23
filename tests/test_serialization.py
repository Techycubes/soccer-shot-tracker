import numpy as np

from src.pose_estimation.detector import PoseFrame, PoseSequence


def test_posesequence_json_roundtrip(tmp_path):
    seq = PoseSequence()
    seq.frames.append(
        PoseFrame(
            frame_index=0,
            timestamp_s=0.0,
            keypoints=np.arange(51, dtype=float).reshape(17, 3),
            confidence=0.9,
        )
    )
    seq.frames.append(
        PoseFrame(
            frame_index=4,  # a gap from frame 0: missing detections aren't stored
            timestamp_s=0.133,
            keypoints=np.ones((17, 3)),
            confidence=0.5,
        )
    )
    path = tmp_path / "clip.json"
    seq.save_json(path)

    loaded = PoseSequence.from_json(path)
    assert len(loaded.frames) == 2
    for original, restored in zip(seq.frames, loaded.frames):
        assert restored.frame_index == original.frame_index
        assert restored.timestamp_s == original.timestamp_s
        assert restored.confidence == original.confidence
        np.testing.assert_array_equal(restored.keypoints, original.keypoints)


def test_save_json_creates_parent_dirs(tmp_path):
    seq = PoseSequence()
    seq.frames.append(
        PoseFrame(0, 0.0, np.zeros((17, 3)), 0.0)
    )
    path = tmp_path / "nested" / "dir" / "clip.json"
    seq.save_json(path)
    assert path.exists()
