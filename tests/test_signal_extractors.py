"""Unit tests for background stabilization, shake energy, phone torque, and pencil projection."""

from __future__ import annotations

import numpy as np

from video_guesser.synthetic import generate_phone_typing_video
from video_guesser.vision.phone_tracker import detect_phone_roi, extract_phone_taps
from video_guesser.vision.shake import detect_impulse_peaks, extract_shake_signal
from video_guesser.vision.stabilizer import load_video_frames, stabilize_frames


def test_stabilizer_and_shake_impulse_detection(tmp_path) -> None:
    vid = generate_phone_typing_video("hello", tmp_path / "phone_hello.mp4", fps=60.0, opposite=True)
    vdata = load_video_frames(str(vid))
    stab_bgr, stab_gray, cam_motion = stabilize_frames(vdata.frames_bgr, vdata.frames_gray, fps=vdata.fps)

    assert len(stab_bgr) == vdata.frame_count
    assert float(np.mean(cam_motion)) > 0.1

    roi = detect_phone_roi(stab_gray)
    shake_energy, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps, roi=roi)
    peaks = detect_impulse_peaks(shake_energy, fps=vdata.fps, min_gap_s=0.12)
    # 5 letters in "hello" -> should recover close to 5 distinct visual impulse peaks.
    assert 4 <= len(peaks) <= 6


def test_phone_torque_left_vs_right_opposite_sign(tmp_path) -> None:
    # 'q' is far left (x=0.05), 'p' is far right (x=0.95).
    vid = generate_phone_typing_video("qp", tmp_path / "phone_qp.mp4", fps=60.0, opposite=True)
    vdata = load_video_frames(str(vid))
    _, stab_gray, _ = stabilize_frames(vdata.frames_bgr, vdata.frames_gray, fps=vdata.fps)
    roi = detect_phone_roi(stab_gray)
    shake_energy, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps, roi=roi)
    trace = extract_phone_taps(stab_gray, fps=vdata.fps, shake_energy=shake_energy, roi=roi, viewpoint="opposite")

    assert len(trace.taps) == 2
    assert trace.taps[0].norm_x < trace.taps[1].norm_x
