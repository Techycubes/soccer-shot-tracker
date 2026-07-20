"""Entry point: python -m src.cli analyze <video_path>."""
from __future__ import annotations

from pathlib import Path

import typer
import yaml

from src.analysis.kinematics import detect_contact_frame, hip_angle, knee_angle
from src.feedback.recommendations import generate_recommendations
from src.pose_estimation.detector import PoseDetector
from src.video.loader import get_video_metadata, iter_frames

app = typer.Typer()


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

    frames = iter_frames(video_path, target_fps=fps)
    pose_sequence = detector.process_video_frames(frames)

    if not pose_sequence.frames:
        typer.echo("No person detected in video.")
        raise typer.Exit(code=1)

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
