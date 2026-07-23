"""Entry point: python -m src.cli analyze <video_path>."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
import yaml

from src.analysis.kinematics import detect_contact_frame, hip_angle, knee_angle
from src.feedback.recommendations import generate_recommendations
from src.pose_estimation.detector import PoseDetector, PoseFrame, PoseSequence
from src.video.annotator import draw_skeleton, open_writer
from src.video.loader import get_video_metadata, iter_frames

app = typer.Typer()


@app.callback()
def main():
    """Soccer shot tracker CLI. Force group mode so the `analyze` subcommand
    name is required, matching the documented `python -m src.cli analyze ...`."""


def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


@app.command()
def analyze(
    video_path: str,
    config_path: str = "configs/default.yaml",
    kicking_side: str = "right",
):
    """Analyze a single shot video and print a feedback report."""
    config = _load_config(config_path)
    metadata = get_video_metadata(video_path)
    fps = config["video"]["target_fps"] or metadata["fps"]

    detector = PoseDetector(
        weights_path=config["pose_model"]["weights"],
        confidence_threshold=config["pose_model"]["confidence_threshold"],
    )

    # Single pass over the video: detect, optionally annotate + write overlay,
    # and collect keypoints — so we only decode the mp4 once.
    conf_threshold = config["pose_model"]["confidence_threshold"]
    annotate = config["output"]["annotated_video"]
    processed_dir = Path(config["output"]["processed_dir"])
    clip_stem = Path(video_path).stem
    annotated_path = processed_dir / f"{clip_stem}_annotated.mp4"

    pose_sequence = PoseSequence()
    writer = None
    try:
        for frame in iter_frames(video_path, target_fps=fps):
            keypoints = detector.detect(frame.image)
            if keypoints is not None:
                pose_sequence.frames.append(
                    PoseFrame(
                        frame_index=frame.index,
                        timestamp_s=frame.timestamp_s,
                        keypoints=keypoints,
                        confidence=float(np.mean(keypoints[:, 2])),
                    )
                )
            if annotate:
                if writer is None:
                    height, width = frame.image.shape[:2]
                    writer = open_writer(annotated_path, fps, (width, height))
                canvas = (
                    draw_skeleton(frame.image, keypoints, conf_threshold)
                    if keypoints is not None
                    else frame.image
                )
                writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()

    if not pose_sequence.frames:
        typer.echo("No person detected in video.")
        raise typer.Exit(code=1)

    keypoints_path = processed_dir / f"{clip_stem}.json"
    pose_sequence.save_json(keypoints_path)

    contact_idx = detect_contact_frame(pose_sequence, kicking_side, fps)
    contact_pose = pose_sequence.frames[contact_idx].keypoints
    plant_side = "left" if kicking_side == "right" else "right"

    features = {
        "plant_knee_angle": knee_angle(contact_pose, plant_side),
        "kicking_knee_angle_at_contact": knee_angle(contact_pose, kicking_side),
        "kicking_hip_angle_at_contact": hip_angle(contact_pose, kicking_side),
    }

    recommendations = generate_recommendations(features)

    typer.echo(f"Processed {len(pose_sequence.frames)} frames from {Path(video_path).name}")
    typer.echo(f"Keypoints saved to {keypoints_path}")
    if annotate:
        typer.echo(f"Annotated video saved to {annotated_path}")
    typer.echo(f"Contact frame: {contact_idx} (t={pose_sequence.frames[contact_idx].timestamp_s:.2f}s)")
    typer.echo("\nFeatures at contact:")
    for name, value in features.items():
        typer.echo(f"  {name}: {value:.1f}")

    typer.echo("\nRecommendations:")
    if recommendations:
        for rec in recommendations:
            typer.echo(f"  - {rec}")
    else:
        typer.echo("  Form looks solid on the checked metrics!")


if __name__ == "__main__":
    app()
