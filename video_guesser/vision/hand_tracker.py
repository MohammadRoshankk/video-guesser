"""Silent finger-kinematics keyboard tap extractor using MediaPipe Hands + optical flow fallback."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.ndimage import gaussian_filter1d

from ..keyboard_layout import HOME_ROW_FINGER_ANCHORS
from ..types import TapObservation, Viewpoint
from .shake import _safe_bandpass, detect_impulse_peaks

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"

_FINGER_LANDMARK_MAP = {
    "thumb": (4, 2),
    "index": (8, 5),
    "middle": (12, 9),
    "ring": (16, 13),
    "pinky": (20, 17),
}


@dataclass
class HandTrace:
    taps: list[TapObservation]
    finger_vel_y: np.ndarray
    finger_speed: np.ndarray
    viewpoint_detected: str
    landmarks_per_frame: list[list[tuple[float, float]]]
    roi: tuple[int, int, int, int]


def _detect_typing_roi(frames_gray: list[np.ndarray]) -> tuple[int, int, int, int]:
    """Find active typing region across frames, ignoring frame-border stabilization artifacts."""
    h, w = frames_gray[0].shape[:2]
    n = len(frames_gray)
    if n < 2:
        return (0, 0, w, h)

    motion = np.zeros((h, w), dtype=np.float32)
    step = max(1, n // 24)
    prev_b = cv2.GaussianBlur(frames_gray[0], (5, 5), 0)
    for i in range(step, n, step):
        curr_b = cv2.GaussianBlur(frames_gray[i], (5, 5), 0)
        motion = np.maximum(motion, cv2.absdiff(prev_b, curr_b).astype(np.float32))
        prev_b = curr_b

    # Exclude outer 12px margin so BORDER_REPLICATE warp artifacts never expand ROI.
    margin = max(8, int(min(h, w) * 0.03))
    motion[:margin, :] = 0
    motion[h - margin :, :] = 0
    motion[:, :margin] = 0
    motion[:, w - margin :] = 0

    thresh = max(10.0, float(np.percentile(motion, 97)) * 0.35)
    mask = (motion >= thresh).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), dtype=np.uint8))
    ys, xs = np.where(mask > 0)
    if len(xs) < 30:
        return (int(w * 0.1), int(h * 0.25), int(w * 0.9), int(h * 0.95))

    x1, x2 = int(np.min(xs)), int(np.max(xs))
    y1, y2 = int(np.min(ys)), int(np.max(ys))
    pad_x = max(18, int((x2 - x1) * 0.16))
    pad_y = max(18, int((y2 - y1) * 0.16))
    return (
        max(margin, x1 - pad_x),
        max(margin, y1 - pad_y),
        min(w - margin, x2 + pad_x),
        min(h - margin, y2 + pad_y),
    )


def _calibrate_observations(
    raw_coords: list[tuple[int, float, float, str | None, float]],
    fps: float,
    is_opposite: bool,
    source: str,
) -> list[TapObservation]:
    """Map raw image (x, y) tap positions into typist-centric normalized [0, 1] QWERTY coords."""
    if not raw_coords:
        return []

    xs = np.array([c[1] for c in raw_coords], dtype=np.float64)
    ys = np.array([c[2] for c in raw_coords], dtype=np.float64)

    if is_opposite:
        xs = -xs
        ys = -ys

    # Anchor horizontal span using observed finger anchors when available, or robust spread.
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    x_span = max(x_max - x_min, 1e-3)
    y_span = max(y_max - y_min, 1e-3)

    # Check if touch-typing finger IDs give an explicit scale anchor.
    anchored = [
        (xs[i], HOME_ROW_FINGER_ANCHORS[raw_coords[i][3]])
        for i in range(len(raw_coords))
        if raw_coords[i][3] in HOME_ROW_FINGER_ANCHORS and raw_coords[i][3] != "thumb"
    ]

    use_anchor_x = False
    a_scale_x, a_bias_x = 1.0, 0.0
    if len(anchored) >= 4:
        obs_x = np.array([p[0] for p in anchored], dtype=np.float64)
        exp_x = np.array([p[1] for p in anchored], dtype=np.float64)
        if np.std(obs_x) > 1e-3 and np.std(exp_x) > 0.08:
            # Linear fit: norm_x = a_scale_x * obs_x + a_bias_x
            cov = float(np.cov(obs_x, exp_x)[0, 1])
            var = float(np.var(obs_x)) + 1e-8
            slope = cov / var
            if 0.0 < slope < 10.0:
                a_scale_x = slope
                a_bias_x = float(np.mean(exp_x) - slope * np.mean(obs_x))
                use_anchor_x = True

    taps: list[TapObservation] = []
    for idx, (frame_idx, _, _, finger_id, strength) in enumerate(raw_coords):
        if use_anchor_x:
            nx = float(np.clip(a_scale_x * xs[idx] + a_bias_x, 0.04, 0.96))
        else:
            nx = float(np.clip(0.08 + 0.84 * (xs[idx] - x_min) / x_span, 0.04, 0.96))

        if y_span < 1e-2:
            ny = 0.44
        else:
            ny = float(np.clip(0.16 + 0.72 * (ys[idx] - y_min) / y_span, 0.10, 0.95))

        taps.append(
            TapObservation(
                frame_idx=int(frame_idx),
                timestamp_s=round(float(frame_idx) / fps, 4),
                norm_x=nx,
                norm_y=ny,
                sigma_x=0.13 if finger_id else 0.16,
                sigma_y=0.20 if finger_id else 0.24,
                source=source,
                finger_id=finger_id,
                impulse_strength=float(strength),
            )
        )
    return taps


def _fallback_flow_taps(
    frames_gray: list[np.ndarray],
    fps: float,
    shake_energy: np.ndarray,
    roi: tuple[int, int, int, int],
    is_opposite: bool,
) -> HandTrace:
    """Optical-flow tap extraction when hand mesh landmarks are unavailable (far/occluded)."""
    n = len(frames_gray)
    x1, y1, x2, y2 = roi
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    flow_energy = np.zeros(n, dtype=np.float64)
    vel_x_arr = np.zeros(n, dtype=np.float64)
    vel_y_arr = np.zeros(n, dtype=np.float64)
    med_vy_arr = np.zeros(n, dtype=np.float64)
    med_vx_arr = np.zeros(n, dtype=np.float64)
    cx_arr = np.full(n, 0.5 * (x1 + x2), dtype=np.float64)
    cy_arr = np.full(n, 0.5 * (y1 + y2), dtype=np.float64)

    prev = np.ascontiguousarray(frames_gray[0][y1:y2, x1:x2])
    rh_roi, rw_roi = prev.shape[:2]
    for i in range(1, n):
        curr = np.ascontiguousarray(frames_gray[i][y1:y2, x1:x2])
        flow = dis.calc(prev, curr, None)
        mag = np.hypot(flow[..., 0], flow[..., 1])
        med_vx_arr[i] = float(np.median(flow[..., 0]))
        med_vy_arr[i] = float(np.median(flow[..., 1]))

        mag_sm = cv2.GaussianBlur(mag, (7, 7), 0)
        peak_val = float(np.max(mag_sm))
        flow_energy[i] = float(np.percentile(mag, 98.0))
        if peak_val >= 0.70:
            py_pk, px_pk = np.unravel_index(int(np.argmax(mag_sm)), mag_sm.shape)
            lx1, lx2 = max(0, int(px_pk) - 22), min(rw_roi, int(px_pk) + 23)
            ly1, ly2 = max(0, int(py_pk) - 22), min(rh_roi, int(py_pk) + 23)
            local_mag = mag[ly1:ly2, lx1:lx2]
            local_mask = local_mag >= max(0.5, float(np.max(local_mag)) * 0.45)
            if np.any(local_mask):
                lys, lxs = np.where(local_mask)
                weights = local_mag[local_mask]
                w_sum = float(np.sum(weights)) + 1e-6
                cx_arr[i] = x1 + lx1 + float(np.sum(lxs * weights) / w_sum)
                cy_arr[i] = y1 + ly1 + float(np.sum(lys * weights) / w_sum)
                vel_x_arr[i] = float(np.mean(flow[ly1:ly2, lx1:lx2, 0][local_mask])) * fps
                vel_y_arr[i] = float(np.mean(flow[ly1:ly2, lx1:lx2, 1][local_mask])) * fps
        else:
            cx_arr[i] = cx_arr[i - 1]
            cy_arr[i] = cy_arr[i - 1]
        prev = curr

    # Median optical flow captures rigid keyboard/surface impact vibration (zero finger-flight bias).
    bp_med = np.hypot(
        _safe_bandpass(med_vx_arr, fps, low_hz=3.5, high_hz=15.0),
        _safe_bandpass(med_vy_arr, fps, low_hz=3.5, high_hz=15.0),
    )
    chassis_imp = gaussian_filter1d(bp_med, sigma=max(0.7, fps * 0.02))
    has_chassis_shake = float(np.percentile(chassis_imp, 95)) > 0.04

    se = shake_energy[:n] if len(shake_energy) >= n else np.zeros(n)
    se_n = se / (float(np.percentile(se, 95)) + 1e-6)
    bp_vy = np.abs(_safe_bandpass(vel_y_arr, fps, low_hz=3.0, high_hz=14.0))
    vy_n = bp_vy / (float(np.percentile(bp_vy, 95)) + 1e-6)
    vx_abs = np.abs(gaussian_filter1d(vel_x_arr, sigma=max(0.6, fps * 0.02)))
    vx_n = vx_abs / (float(np.percentile(vx_abs, 95)) + 1e-6)
    dwell_gate = 1.0 / (1.0 + 2.5 * vx_n)

    if has_chassis_shake:
        ch_n = chassis_imp / (float(np.percentile(chassis_imp, 95)) + 1e-6)
        combined = gaussian_filter1d(0.78 * ch_n + 0.22 * vy_n * dwell_gate, sigma=max(0.7, fps * 0.02))
    else:
        combined = gaussian_filter1d((0.65 * vy_n + 0.35 * se_n) * dwell_gate, sigma=max(0.7, fps * 0.02))

    peaks = detect_impulse_peaks(combined, fps, min_gap_s=0.14, rel_height=0.12)
    raw_coords: list[tuple[int, float, float, str | None, float]] = []
    for p in peaks:
        lo, hi = max(0, p), min(n, p + 3)
        best_i = lo + int(np.argmax(flow_energy[lo:hi]))
        raw_coords.append((int(p), float(cx_arr[best_i]), float(cy_arr[best_i]), None, float(combined[p])))

    taps = _calibrate_observations(raw_coords, fps, is_opposite=is_opposite, source="flow_kinematics")
    landmarks_per_frame = [[(float(cx_arr[i]), float(cy_arr[i]))] for i in range(n)]
    return HandTrace(
        taps=taps,
        finger_vel_y=vel_y_arr.astype(np.float32),
        finger_speed=(flow_energy * fps).astype(np.float32),
        viewpoint_detected="opposite" if is_opposite else "direct",
        landmarks_per_frame=landmarks_per_frame,
        roi=roi,
    )


def extract_keyboard_taps(
    frames_bgr: list[np.ndarray],
    frames_gray: list[np.ndarray],
    fps: float,
    shake_energy: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    viewpoint: Viewpoint = "auto",
    model_path: str | Path | None = None,
) -> HandTrace:
    """Detect silent finger taps using MediaPipe 3D hand pose + optical-flow fallback."""
    n = len(frames_bgr)
    h, w = frames_gray[0].shape[:2]
    if roi is None:
        roi = _detect_typing_roi(frames_gray)

    mpath = Path(model_path) if model_path is not None else _DEFAULT_MODEL_PATH
    if not mpath.exists():
        return _fallback_flow_taps(
            frames_gray, fps, shake_energy, roi, is_opposite=(viewpoint == "opposite")
        )

    x1, y1, x2, y2 = roi
    rw, rh = max(16, x2 - x1), max(16, y2 - y1)
    scale = max(1.0, 320.0 / float(min(rw, rh)))
    up_w, up_h = min(960, int(round(rw * scale))), min(960, int(round(rh * scale)))

    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(mpath)),
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    finger_names = [
        f"{side}_{fname}"
        for side in ("L", "R")
        for fname in ("thumb", "index", "middle", "ring", "pinky")
    ]
    trajectories: dict[str, np.ndarray] = {
        fn: np.full((n, 2), np.nan, dtype=np.float64) for fn in finger_names
    }
    wrist_x_pairs: list[tuple[float, float]] = []
    landmarks_per_frame: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    detected_frames = 0

    with mp_vision.HandLandmarker.create_from_options(opts) as detector:
        for i in range(n):
            crop = frames_bgr[i][y1:y2, x1:x2]
            if scale > 1.05:
                crop = cv2.resize(crop, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = detector.detect(mp_img)
            if not res.hand_landmarks:
                continue

            detected_frames += 1
            left_wx, right_wx = None, None
            for hand_idx, lm_list in enumerate(res.hand_landmarks):
                label = "Right"
                if res.handedness and hand_idx < len(res.handedness) and res.handedness[hand_idx]:
                    label = res.handedness[hand_idx][0].category_name
                side = "L" if label.lower().startswith("l") else "R"

                pts_frame = [
                    (x1 + lm.x * rw, y1 + lm.y * rh) for lm in lm_list
                ]
                landmarks_per_frame[i].extend(pts_frame)

                wx = pts_frame[0][0]
                if side == "L":
                    left_wx = wx
                else:
                    right_wx = wx

                for fname, (tip_id, mcp_id) in _FINGER_LANDMARK_MAP.items():
                    key = f"{side}_{fname}"
                    # Blend fingertip (0.75) + MCP knuckle (0.25) for resilience to screen occlusion.
                    tx, ty = pts_frame[tip_id]
                    mx, my = pts_frame[mcp_id]
                    trajectories[key][i] = [0.75 * tx + 0.25 * mx, 0.75 * ty + 0.25 * my]

            if left_wx is not None and right_wx is not None:
                wrist_x_pairs.append((left_wx, right_wx))

    if detected_frames < max(3, int(0.18 * n)):
        return _fallback_flow_taps(
            frames_gray, fps, shake_energy, roi, is_opposite=(viewpoint == "opposite")
        )

    if viewpoint == "auto":
        # Opposite camera sees anatomical Left hand on the right side of the image.
        is_opposite = bool(
            wrist_x_pairs and float(np.median([p[0] - p[1] for p in wrist_x_pairs])) > 0.0
        )
    else:
        is_opposite = viewpoint == "opposite"

    # Interpolate brief landmark dropouts and compute per-finger tap impulse energy.
    idx_grid = np.arange(n)
    per_finger_energy: dict[str, np.ndarray] = {}
    per_finger_vy: dict[str, np.ndarray] = {}
    active_fingers: list[str] = []

    for key, arr in trajectories.items():
        valid = np.isfinite(arr[:, 0])
        if np.sum(valid) < max(3, int(0.15 * n)):
            continue
        active_fingers.append(key)
        for dim in (0, 1):
            arr[:, dim] = np.interp(idx_grid, idx_grid[valid], arr[valid, dim])
        sm_y = gaussian_filter1d(arr[:, 1], sigma=max(0.6, fps * 0.02))
        vy = np.gradient(sm_y) * fps
        hp_y = sm_y - gaussian_filter1d(sm_y, sigma=max(2.0, fps * 0.14))
        # Downward key press (+dy) + sharp vertical velocity reversal energy.
        energy = np.maximum(0.0, hp_y) * 2.0 + np.abs(vy) / max(fps, 1.0)
        per_finger_vy[key] = vy
        per_finger_energy[key] = energy

    if not active_fingers:
        return _fallback_flow_taps(frames_gray, fps, shake_energy, roi, is_opposite=is_opposite)

    stacked = np.vstack([per_finger_energy[k] for k in active_fingers])
    max_finger_env = np.max(stacked, axis=0)
    max_vel_y = per_finger_vy[active_fingers[0]].copy()
    for i in range(n):
        best_f = max(active_fingers, key=lambda k: per_finger_energy[k][i])
        max_vel_y[i] = per_finger_vy[best_f][i]

    se = shake_energy[:n] if len(shake_energy) >= n else np.zeros(n)
    se_n = se / (float(np.percentile(se, 95)) + 1e-6)
    fe_n = max_finger_env / (float(np.percentile(max_finger_env, 95)) + 1e-6)
    combined = gaussian_filter1d(0.72 * fe_n + 0.28 * se_n, sigma=max(0.7, fps * 0.02))

    peaks = detect_impulse_peaks(combined, fps, min_gap_s=0.10, rel_height=0.22)
    raw_coords: list[tuple[int, float, float, str | None, float]] = []
    for p in peaks:
        lo, hi = max(0, p - 1), min(n, p + 2)
        best_key = max(active_fingers, key=lambda k: float(np.max(per_finger_energy[k][lo:hi])))
        sub_i = lo + int(np.argmax(per_finger_energy[best_key][lo:hi]))
        px, py = trajectories[best_key][sub_i]
        fid = "thumb" if best_key.endswith("_thumb") else best_key
        raw_coords.append((int(p), float(px), float(py), fid, float(combined[p])))

    taps = _calibrate_observations(raw_coords, fps, is_opposite=is_opposite, source="finger_kinematics")
    speed_sig = np.abs(max_vel_y)
    return HandTrace(
        taps=taps,
        finger_vel_y=max_vel_y.astype(np.float32),
        finger_speed=speed_sig.astype(np.float32),
        viewpoint_detected="opposite" if is_opposite else "direct",
        landmarks_per_frame=landmarks_per_frame,
        roi=roi,
    )
