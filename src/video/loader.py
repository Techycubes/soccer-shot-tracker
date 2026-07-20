"""mp4 ingestion: frame extraction and resampling."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    timestamp_s: float
    image: np.ndarray


def iter_frames(video_path: str | Path, target_fps: float | None = None):
    """Yield Frame objects from an mp4, optionally resampled to target_fps."""
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = 1.0 if not target_fps else max(source_fps / target_fps, 1.0)

    index = 0
    next_take = 0.0
    frame_number = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if frame_number >= next_take:
                yield Frame(index=index, timestamp_s=frame_number / source_fps, image=image)
                index += 1
                next_take += stride
            frame_number += 1
    finally:
        cap.release()


def get_video_metadata(video_path: str | Path) -> dict:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    metadata = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return metadata
