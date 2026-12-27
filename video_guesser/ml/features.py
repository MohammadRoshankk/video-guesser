"""Domain-invariant spatiotemporal kinematic feature extraction for CTC sequence models."""

from __future__ import annotations

import numpy as np

from ..types import FrameSignal, StrokePoint, TapObservation

FEATURE_DIM = 12


def _resample_matrix(mat: np.ndarray, ts: np.ndarray, target_fps: float = 30.0) -> np.ndarray:
    """Resample a (T, D) feature matrix to canonical `target_fps` so 30/60/120 FPS look alike."""
    if len(mat) < 4 or len(ts) < 2:
        return mat
    duration = float(ts[-1] - ts[0])
    if duration <= 0.05:
        return mat
    target_n = max(8, int(round(duration * target_fps)))
    if abs(target_n - len(mat)) <= 2:
        return mat
    t_new = np.linspace(float(ts[0]), float(ts[-1]), target_n)
    out = np.zeros((target_n, mat.shape[1]), dtype=np.float32)
    for d in range(mat.shape[1]):
        out[:, d] = np.interp(t_new, ts, mat[:, d]).astype(np.float32)
    return out


def extract_stroke_features(
    points: list[StrokePoint],
    shake_energy: np.ndarray | None = None,
    target_fps: float = 30.0,
) -> np.ndarray:
    """Convert a pencil/pen trajectory into a normalized `(T', 12)` kinematic tensor."""
    n = len(points)
    if n < 2:
        return np.zeros((max(1, n), FEATURE_DIM), dtype=np.float32)

    ts = np.array([p.timestamp_s for p in points], dtype=np.float64)
    xs = np.array([p.x for p in points], dtype=np.float64)
    ys = np.array([p.y for p in points], dtype=np.float64)
    pen = np.array([1.0 if p.pen_down else 0.0 for p in points], dtype=np.float64)

    # First-order velocities & scale normalization (invariant to camera distance / zoom).
    dx = np.gradient(xs)
    dy = np.gradient(ys)
    raw_speed = np.hypot(dx, dy)
    active_speeds = raw_speed[pen > 0.5]
    scale = float(np.percentile(active_speeds, 90)) if len(active_speeds) >= 3 else float(np.percentile(raw_speed, 90))
    scale = max(scale, 1e-3)

    dx_n = np.clip(dx / scale, -5.0, 5.0)
    dy_n = np.clip(dy / scale, -5.0, 5.0)
    speed_n = np.clip(np.hypot(dx_n, dy_n), 0.0, 6.0)
    accel_n = np.clip(np.gradient(speed_n), -4.0, 4.0)

    theta = np.where(raw_speed > 1e-5, np.arctan2(dy, dx), 0.0)
    sin_t = np.where(raw_speed > 1e-5, np.sin(theta), 0.0)
    cos_t = np.where(raw_speed > 1e-5, np.cos(theta), 0.0)
    curv = np.clip(np.gradient(np.unwrap(theta)) / np.pi, -1.0, 1.0)

    # Centered relative page coordinates normalized by vertical stroke span.
    y_span = max(float(np.percentile(ys, 95) - np.percentile(ys, 5)), scale * 4.0, 1e-3)
    rel_x = np.clip((xs - float(np.mean(xs))) / y_span, -4.0, 4.0)
    rel_y = np.clip((ys - float(np.mean(ys))) / y_span, -3.0, 3.0)

    if shake_energy is not None and len(shake_energy) == n:
        se = shake_energy.astype(np.float64)
        se_n = np.clip(se / (float(np.percentile(se, 95)) + 1e-5), 0.0, 4.0)
    else:
        se_n = np.zeros(n, dtype=np.float64)

    feats = np.column_stack(
        [
            dx_n,
            dy_n,
            speed_n,
            accel_n,
            sin_t,
            cos_t,
            curv,
            pen,
            rel_x,
            rel_y,
            se_n,
            np.zeros(n, dtype=np.float64),
        ]
    ).astype(np.float32)

    return _resample_matrix(feats, ts, target_fps=target_fps)


def extract_multimodal_features(
    signals: list[FrameSignal],
    taps: list[TapObservation] | None = None,
    pencil_points: list[StrokePoint] | None = None,
    target_fps: float = 30.0,
) -> np.ndarray:
    """Build unified `(T', 12)` features across phone, keyboard, or pencil modes."""
    if pencil_points and len(pencil_points) >= 4:
        se = np.array([s.shake_energy for s in signals], dtype=np.float32) if len(signals) == len(pencil_points) else None
        return extract_stroke_features(pencil_points, shake_energy=se, target_fps=target_fps)

    n = len(signals)
    if n < 2:
        return np.zeros((max(1, n), FEATURE_DIM), dtype=np.float32)

    ts = np.array([s.timestamp_s for s in signals], dtype=np.float64)
    se = np.array([s.shake_energy for s in signals], dtype=np.float64)
    pv = np.array([s.phone_pitch_vel for s in signals], dtype=np.float64)
    rv = np.array([s.phone_roll_vel for s in signals], dtype=np.float64)
    rz = np.array([s.phone_recoil_z for s in signals], dtype=np.float64)
    fvy = np.array([s.finger_vel_y for s in signals], dtype=np.float64)
    fsp = np.array([s.finger_speed for s in signals], dtype=np.float64)

    def _n(arr: np.ndarray) -> np.ndarray:
        s = float(np.percentile(np.abs(arr), 95)) + 1e-5
        return np.clip(arr / s, -5.0, 5.0)

    tap_pulse = np.zeros(n, dtype=np.float64)
    tap_x = np.full(n, 0.5, dtype=np.float64)
    tap_y = np.full(n, 0.5, dtype=np.float64)
    if taps:
        for t in taps:
            lo = max(0, t.frame_idx - 1)
            hi = min(n, t.frame_idx + 2)
            tap_pulse[lo:hi] = 1.0
            tap_x[lo:hi] = t.norm_x
            tap_y[lo:hi] = t.norm_y

    feats = np.column_stack(
        [
            _n(rv),
            _n(pv),
            _n(fsp),
            _n(fvy),
            _n(se),
            _n(rz),
            tap_pulse,
            tap_x - 0.5,
            tap_y - 0.5,
            np.gradient(_n(se)),
            np.gradient(_n(rv)),
            np.gradient(_n(pv)),
        ]
    ).astype(np.float32)

    return _resample_matrix(feats, ts, target_fps=target_fps)
