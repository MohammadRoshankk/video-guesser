# Silent Video-to-Text Guesser

Guess typed or handwritten text from **silent video only (zero audio)** using:
1. **Background Stabilization, Inverse $\mathrm{SE}(2)$ Pan Compensation & Micro-Shake Extraction** (`DISOpticalFlow` + LK/RANSAC + Butterworth bandpass filtering)
2. **Phone 6-DoF Torque Tracking** (`calcOpticalFlowPyrLK` + `solvePnP` pitch/roll deflection to screen-quadrant mapping)
3. **Finger Kinematics** (`MediaPipe HandLandmarker` with far-ROI upscaling + optical-flow fallback)
4. **Rigid-Body Pencil Shaft Extrapolation** (template re-anchoring + occluded tip projection + stacked-word unrolling + Chamfer / encoder-adapted `TrOCR-small`)
5. **Trainable PyTorch `TrajectoryCTCNet` (`1D-CNN + BiGRU + CTC`) + `wordfreq` Trie Beam Search**

## Research Paper & Documentation

- **[Silent_Video_Handwriting_Paper.pdf](Silent_Video_Handwriting_Paper.pdf)** — Full 19-page research report covering methods, mathematical equations, real experiment plots, 10-clip dataset, held-out results, and limitations.
- **[Video_Guesser_Plain_English_Guide.pdf](Video_Guesser_Plain_English_Guide.pdf)** — Accessible companion guide.

## Setup & Usage

```bash
# Run built-in silent opposite-view demos
.venv/bin/python -m video_guesser.cli demo --mode phone --text "hello world"
.venv/bin/python -m video_guesser.cli demo --mode keyboard --text "secret note"
.venv/bin/python -m video_guesser.cli demo --mode pencil --text "good day"

# Analyze your own silent video
.venv/bin/python -m video_guesser.cli analyze path/to/video.mp4 --mode auto --viewpoint auto --out-video annotated.mp4

# Optional: download lightweight HuggingFace microsoft/trocr-small-handwritten once
.venv/bin/python -m video_guesser.cli download-trocr

# Feed paired real videos and fine-tune TrajectoryCTCNet / TrOCR encoder
.venv/bin/python -m video_guesser.cli collect path/to/clip.mp4 --text "hello world" --mode pencil --viewpoint auto
.venv/bin/python -m video_guesser.cli train --data-dir training_data --epochs 18
.venv/bin/python -m video_guesser.cli train-trocr --data-dir training_data --epochs 3

# Launch the interactive web UI (Upload -> Analyze -> Confirm Exact Text -> Fine-Tune loop)
.venv/bin/python -m video_guesser.cli serve --host 127.0.0.1 --port 8000
```

## Run Tests

```bash
MPLCONFIGDIR=/tmp .venv/bin/pytest -v
```
