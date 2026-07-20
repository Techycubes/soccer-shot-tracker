# Soccer Shot Tracker — Project Plan

## Vision
A tool that takes an mp4 video of a soccer player striking a ball, tracks their
body pose through the shot, analyzes the mechanics, and returns concrete
feedback on how to improve technique. Long-term, the pipeline should
generalize to other sports (basketball jump shot, golf swing, baseball pitch)
by swapping the sport-specific analysis/rules layer.

## Core Idea
1. **Ingest** an mp4 video of a single shot (or a folder of clips).
2. **Track** the body with a pose-estimation model (Ultralytics YOLOv8-Pose)
   frame by frame, producing keypoint coordinates (ankles, knees, hips,
   shoulders, etc.) over time.
3. **Extract kinematics** from the keypoints: joint angles, plant-foot
   position, hip/shoulder rotation, backswing angle, follow-through, contact
   frame detection, ball-contact foot, timing/tempo between phases.
4. **Compare** the extracted kinematics against:
   - a rule-based set of coaching heuristics (e.g. "plant foot should be
     ~knee-width from the ball", "non-kicking arm should extend for balance"),
     and/or
   - a learned reference model built from labeled professional shot clips
     (statistical ranges / a trained classifier or regressor), to catch
     things heuristics miss.
5. **Score + Recommend**: produce a per-phase breakdown (approach, plant,
   backswing, strike, follow-through) with a score and 2-4 specific,
   actionable recommendations, plus optionally an annotated output video with
   skeleton overlay and angle callouts.

## Shot Phases to Model
- Approach / run-up
- Plant foot placement
- Backswing (hip/knee flexion of kicking leg)
- Strike (contact frame — detected via ankle acceleration spike near ball)
- Follow-through
- Recovery / landing

## Tech Stack
- **Language**: Python 3.10+
- **Pose tracking**: `ultralytics` YOLOv8-Pose (`yolov8n-pose.pt` /
  `yolov8m-pose.pt`) for 2D keypoints per frame. Consider YOLOv8 + a
  lightweight 2D->3D lifting model later if side-on 2D angles aren't
  sufficient.
- **Video I/O**: OpenCV (`opencv-python`) for frame extraction, annotation,
  and writing output videos.
- **Numerics**: NumPy / pandas for keypoint time-series and angle
  computation; SciPy for smoothing/filtering (e.g. Savitzky-Golay on noisy
  keypoints).
- **ML for comparison model**: scikit-learn to start (simple regression /
  classification over engineered kinematic features from labeled pro clips).
  Revisit with a small PyTorch model only if engineered features prove
  insufficient.
- **CLI**: `argparse` or `typer` entry point (`src/cli.py`) — pass in a video,
  get a report + annotated video out.
- **Config**: YAML config for model paths, thresholds, phase-detection
  parameters (`configs/default.yaml`).
- **Tests**: `pytest` for kinematics math (angle calculations, phase
  segmentation) using synthetic keypoint fixtures — no need for real video in
  unit tests.

## Data Plan
- `data/raw/` — original user-submitted mp4s (gitignored, local only).
- `data/processed/` — extracted keypoint JSON/CSV per clip, cached so we don't
  re-run YOLO every time.
- `data/reference_shots/` — professional shot clips + their extracted
  keypoints, used to build the "good form" reference distributions/model.
  Note: only use footage you have the rights to use (licensed, public
  domain, or your own recordings) — do not scrape/download copyrighted
  broadcast footage without permission.
- Video files themselves are never committed to git; only code, configs, and
  small derived feature files (CSV/JSON) that don't reproduce the source
  video.

## Milestones
1. **M0 — Scaffold** (this commit): repo structure, plan, dependency list,
   empty modules with clear responsibilities.
2. **M1 — Pose pipeline**: load an mp4, run YOLOv8-Pose per frame, save
   keypoints to `data/processed/<clip>.json`, draw a debug skeleton overlay
   video to confirm tracking quality.
3. **M2 — Kinematics + phase segmentation**: compute joint angles over time,
   auto-detect contact frame and phase boundaries, unit tests on synthetic
   keypoint sequences.
4. **M3 — Heuristic feedback engine**: hand-written coaching rules over the
   kinematic features, produces a text + score report for a single clip.
5. **M4 — Reference model from pro clips**: collect/label a small set of pro
   reference shots, extract the same features, build a comparison model
   (start with simple statistical bands or a scikit-learn model) to flag
   deviations beyond the rule-based checks.
6. **M5 — Report/UI polish**: annotated output video (skeleton + angle
   callouts + phase labels burned in), a simple report (Markdown/HTML/JSON).
7. **M6 — Generalize**: extract the phase-segmentation/kinematics/feedback
   interfaces so a new sport just plugs in its own keypoint-of-interest list
   and rule set.

## Open Questions / Decisions for Later
- Single fixed camera angle assumed for v1 (e.g. side-on) — multi-angle or
  arbitrary camera angle support is a stretch goal.
- 2D angles from a single camera are viewpoint-dependent; note this as a
  known limitation in early reports rather than pretending precision we
  don't have.
- Licensing/rights for any "professional shot" reference footage must be
  confirmed before it's added to `data/reference_shots/`.
