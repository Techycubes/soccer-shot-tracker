# Soccer Shot Tracker

Analyzes soccer shooting form from mp4 video using body pose tracking, and
gives feedback on how to improve technique.

- Pose tracking via Ultralytics YOLOv8-Pose
- Kinematic feature extraction (joint angles, phase segmentation, contact
  frame detection)
- Rule-based + learned feedback comparing your shot against good-form
  references
- Designed to eventually generalize beyond soccer to other sports

See [PLAN.md](PLAN.md) for the full design and milestone roadmap.

## Status

M1 complete: the pose pipeline runs end to end. `analyze` loads an mp4, runs
YOLOv8-Pose per frame, caches keypoints to `data/processed/<clip>.json`, and
writes a debug skeleton-overlay video to `data/processed/<clip>_annotated.mp4`.
Kinematics/phase segmentation (M2) and the feedback engine (M3) are next. See
[PLAN.md](PLAN.md) for the roadmap.

## Project Layout

```
soccer-shot-tracker/
├── PLAN.md                 # design doc + roadmap
├── requirements.txt
├── configs/
│   └── default.yaml        # model paths, thresholds, phase params
├── data/
│   ├── raw/                 # your input videos (gitignored)
│   ├── processed/           # cached extracted keypoints
│   └── reference_shots/     # pro/reference clips + keypoints (gitignored)
├── models/                  # downloaded/trained model weights (gitignored)
├── notebooks/                # exploration notebooks
├── scripts/                  # one-off utility scripts
├── src/
│   ├── cli.py               # entry point
│   ├── video/                # mp4 loading, frame extraction, annotation
│   ├── pose_estimation/      # YOLOv8-Pose wrapper
│   ├── analysis/             # kinematics, phase segmentation, comparison
│   └── feedback/             # recommendation generation
└── tests/                    # pytest unit tests
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

## Usage (planned)

```bash
python -m src.cli analyze data/raw/my_shot.mp4
```
