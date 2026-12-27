"""Sub-pixel micro-shaking and impact recoil energy extraction without audio."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def _safe_bandpass(signal: np.ndarray, fps: float, low_hz: float = 3.5, high_hz: float = 14.0) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter, adapting safely to short/low-FPS clips."""
    n = len(signal)
    if n < 12 or fps <= 4.0:
        # High-pass fallback via local mean subtraction for very short clips.
        return signal - gaussian_filter1d(signal, sigma=max(1.5, fps * 0.08))

    nyq = 0.5 * fps
    lo = min(max(low_hz, 0.5), nyq * 0.45)
    hi = min(high_hz, nyq * 0.88)
    if hi <= lo * 1.15:
        return signal - gaussian_filter1d(signal, sigma=max(1.5, fps * 0.08))

    sos = butter(3, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), max(0, n - 2))
    if padlen < 3:
        return signal - gaussian_filter1d(signal, sigma=1.5)
    return sosfiltfilt(sos, signal, padlen=padlen)


def extract_shake_signal(
    frames_gray: list[np.ndarray],
    fps: float,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-frame (shake_energy, median_vx, median_vy) via dense optical flow.

    Uses DISOpticalFlow inside the ROI and bandpass-filters rigid recoil + local motion
    impulses to recover tap timestamps purely visually.
    """
    n = len(frames_gray)
    if n < 2:
        zeros = np.zeros(n, dtype=np.float32)
        return zeros, zeros.copy(), zeros.copy()

    h, w = frames_gray[0].shape[:2]
    if roi is None:
        x1, y1, x2, y2 = int(w * 0.04), int(h * 0.04), int(w * 0.96), int(h * 0.96)
    else:
        x1, y1, x2, y2 = roi
        x1 = max(0, min(w - 8, x1))
        y1 = max(0, min(h - 8, y1))
        x2 = max(x1 + 8, min(w, x2))
        y2 = max(y1 + 8, min(h, y2))

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    med_vx = np.zeros(n, dtype=np.float64)
    med_vy = np.zeros(n, dtype=np.float64)
    p90_mag = np.zeros(n, dtype=np.float64)

    prev_crop = np.ascontiguousarray(frames_gray[0][y1:y2, x1:x2])
    for i in range(1, n):
        curr_crop = np.ascontiguousarray(frames_gray[i][y1:y2, x1:x2])
        flow = dis.calc(prev_crop, curr_crop, None)
        vx = flow[..., 0]
        vy = flow[..., 1]
        mag = np.hypot(vx, vy)

        # Robust rigid translation impulse + high-percentile local impulse energy.
        med_vx[i] = float(np.median(vx))
        med_vy[i] = float(np.median(vy))
        p90_mag[i] = float(np.percentile(mag, 90))
        prev_crop = curr_crop

    bp_vx = _safe_bandpass(med_vx, fps)
    bp_vy = _safe_bandpass(med_vy, fps)
    bp_mag = _safe_bandpass(p90_mag, fps)

    raw_energy = np.hypot(bp_vx, bp_vy) + 0.55 * np.abs(bp_mag)
    shake_energy = gaussian_filter1d(raw_energy, sigma=max(0.8, fps * 0.025))
    return (
        shake_energy.astype(np.float32),
        med_vx.astype(np.float32),
        med_vy.astype(np.float32),
    )


def detect_impulse_peaks(
    signal: np.ndarray,
    fps: float,
    min_gap_s: float = 0.11,
    rel_height: float = 0.14,
) -> np.ndarray:
    """Find salient impulse peak frame indices in a 1D shake or torque envelope.

    Uses low-percentile noise floor estimation so rapid typing (high duty cycle)
    never inflates the threshold above quiet center-key taps.
    """
    if len(signal) < 4:
        return np.array([], dtype=np.int64)

    # Ignore 1-frame border artifacts at start/end when estimating range.
    core = signal[1:-1] if len(signal) > 6 else signal
    noise_floor = float(np.percentile(core, 15))
    peak_ref = float(np.percentile(core, 96))
    span = peak_ref - noise_floor
    if span < 1e-4:
        return np.array([], dtype=np.int64)

    # Estimate quiet-period noise spread from the bottom 35% of samples.
    quiet = core[core <= float(np.percentile(core, 40))]
    quiet_std = float(np.std(quiet)) if len(quiet) > 2 else 0.0

    height_thresh = max(noise_floor + 3.0 * quiet_std, noise_floor + rel_height * span)
    min_dist = max(2, int(round(min_gap_s * fps)))
    prom = max(2.0 * quiet_std, 0.10 * span)

    peaks, _ = find_peaks(signal, height=height_thresh, distance=min_dist, prominence=prom)
    return peaks.astype(np.int64)
