"""6-DoF rigid-body phone tracking and torque-to-key inference without audio."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..types import TapObservation, Viewpoint
from .shake import _safe_bandpass, detect_impulse_peaks


@dataclass
class PhoneTrace:
    taps: list[TapObservation]
    pitch_vel: np.ndarray
    roll_vel: np.ndarray
    recoil_z: np.ndarray
    impulse_env: np.ndarray
    corners_per_frame: list[np.ndarray]
    roi: tuple[int, int, int, int]


def detect_phone_roi_with_score(
    frames_gray: list[np.ndarray],
    margin_pad: float = 0.04,
) -> tuple[tuple[int, int, int, int], float]:
    """Locate held phone bounding box (x1, y1, x2, y2) and its rectangular-motion confidence."""
    h, w = frames_gray[0].shape[:2]
    frame_area = float(h * w)
    n = len(frames_gray)
    sample_idxs = np.linspace(0, max(0, n - 2), min(10, max(1, n - 1)), dtype=int)

    motion_acc = np.zeros((h, w), dtype=np.float32)
    for idx in sample_idxs:
        if idx + 1 < n:
            diff = cv2.absdiff(frames_gray[idx], frames_gray[idx + 1]).astype(np.float32)
            motion_acc += diff
    if len(sample_idxs) > 0:
        motion_acc /= float(len(sample_idxs))

    best_score = -1.0
    best_rect_confidence = 0.0
    best_box: tuple[int, int, int, int] | None = None

    for idx in sample_idxs[:5]:
        blur = cv2.GaussianBlur(frames_gray[idx], (5, 5), 0)
        edges = cv2.Canny(blur, 40, 130)
        edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.012 * frame_area or area > 0.65 * frame_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 24 or bh < 36:
                continue
            aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
            if not (1.35 <= aspect <= 2.65):
                continue
            rect_area = float(bw * bh)
            rectangularity = area / max(1.0, rect_area)
            # Prefer upright smartphone rectangles with internal edge/motion activity.
            roi_motion = float(np.mean(motion_acc[by : by + bh, bx : bx + bw]))
            upright_bonus = 1.25 if bh > bw else 0.85
            score = (rectangularity * upright_bonus) * (1.0 + roi_motion) * np.sqrt(rect_area)
            if score > best_score:
                best_score = score
                best_box = (bx, by, bx + bw, by + bh)
                if bh > bw and rectangularity >= 0.65:
                    best_rect_confidence = max(best_rect_confidence, rectangularity * roi_motion)

    if best_box is None:
        # Fallback: bounding box around active foreground motion.
        thresh = max(3.0, float(np.percentile(motion_acc, 92)))
        mask = (motion_acc >= thresh).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))
        ys, xs = np.where(mask > 0)
        if len(xs) > 40:
            x1, x2 = int(np.min(xs)), int(np.max(xs))
            y1, y2 = int(np.min(ys)), int(np.max(ys))
            best_box = (x1, y1, max(x1 + 32, x2), max(y1 + 48, y2))
        else:
            best_box = (int(w * 0.3), int(h * 0.2), int(w * 0.7), int(h * 0.85))

    x1, y1, x2, y2 = best_box
    pw = int((x2 - x1) * margin_pad)
    ph = int((y2 - y1) * margin_pad)
    box = (
        max(0, x1 - pw),
        max(0, y1 - ph),
        min(w, x2 + pw),
        min(h, y2 + ph),
    )
    return box, float(best_rect_confidence)


def detect_phone_roi(
    frames_gray: list[np.ndarray],
    margin_pad: float = 0.04,
) -> tuple[int, int, int, int]:
    """Locate the held smartphone bounding box (x1, y1, x2, y2) via edges + motion."""
    box, _ = detect_phone_roi_with_score(frames_gray, margin_pad=margin_pad)
    return box


def _seed_phone_points(gray: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Combine corner features and an interior grid inside the phone polygon."""
    x_min = max(0, int(np.min(corners[:, 0])))
    y_min = max(0, int(np.min(corners[:, 1])))
    x_max = min(gray.shape[1], int(np.max(corners[:, 0])))
    y_max = min(gray.shape[0], int(np.max(corners[:, 1])))

    mask = np.zeros_like(gray, dtype=np.uint8)
    poly = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.fillConvexPoly(mask, poly, 255)
    # Erode slightly to avoid background edge contamination.
    mask = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8), iterations=1)

    pts_list: list[np.ndarray] = []
    feat = cv2.goodFeaturesToTrack(gray, maxCorners=80, qualityLevel=0.01, minDistance=6, mask=mask)
    if feat is not None and len(feat) > 0:
        pts_list.append(feat.reshape(-1, 2))

    # Uniform grid inside polygon so even low-texture phone backs track cleanly.
    if x_max > x_min + 12 and y_max > y_min + 12:
        xs = np.linspace(x_min + 4, x_max - 4, 7)
        ys = np.linspace(y_min + 4, y_max - 4, 11)
        gx, gy = np.meshgrid(xs, ys)
        grid = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
        inside = [
            pt for pt in grid
            if cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0
        ]
        if inside:
            pts_list.append(np.array(inside, dtype=np.float32))

    if not pts_list:
        return np.empty((0, 1, 2), dtype=np.float32)
    merged = np.vstack(pts_list).astype(np.float32)
    return merged.reshape(-1, 1, 2)


def extract_phone_taps(
    frames_gray: list[np.ndarray],
    fps: float,
    shake_energy: np.ndarray,
    roi: tuple[int, int, int, int] | None = None,
    viewpoint: Viewpoint = "opposite",
) -> PhoneTrace:
    """Track 6-DoF phone pose via planar corners + solvePnP and recover tap quadrants."""
    n = len(frames_gray)
    h, w = frames_gray[0].shape[:2]
    if roi is None:
        roi = detect_phone_roi(frames_gray)

    x1, y1, x2, y2 = roi
    bw = max(24.0, float(x2 - x1))
    bh = max(36.0, float(y2 - y1))

    # Canonical 4 corners: TL, TR, BR, BL.
    init_corners = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
    )
    corners_per_frame: list[np.ndarray] = [init_corners.copy()]

    # Normalized 3D phone model (aspect ratio preserved, width = 1.0).
    aspect = bh / bw
    obj_3d = np.array(
        [
            [-0.5, -0.5 * aspect, 0.0],
            [0.5, -0.5 * aspect, 0.0],
            [0.5, 0.5 * aspect, 0.0],
            [-0.5, 0.5 * aspect, 0.0],
        ],
        dtype=np.float64,
    )
    focal = 1.25 * float(max(w, h))
    cam_mtx = np.array(
        [[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.array([[0.0], [0.0], [focal / bw]], dtype=np.float64)
    cv2.solvePnP(obj_3d, init_corners.astype(np.float64), cam_mtx, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)

    grad_zx = np.zeros(n, dtype=np.float64)  # R[2, 0]: right edge away (+) / toward (-) camera
    grad_zy = np.zeros(n, dtype=np.float64)  # R[2, 1]: bottom edge away (+) / toward (-) camera
    z_depth = np.zeros(n, dtype=np.float64)

    rmat0, _ = cv2.Rodrigues(rvec)
    grad_zx[0] = float(rmat0[2, 0])
    grad_zy[0] = float(rmat0[2, 1])
    z_depth[0] = float(tvec[2, 0])

    lk_params = dict(
        winSize=(15, 15),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.01),
    )

    curr_corners = init_corners.copy()
    for i in range(1, n):
        prev_g = frames_gray[i - 1]
        curr_g = frames_gray[i]
        p0 = _seed_phone_points(prev_g, curr_corners)
        if len(p0) >= 8:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, p0, None, **lk_params)
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_g, prev_g, p1, None, **lk_params)
            if p1 is not None and p0_back is not None and st1 is not None and st2 is not None:
                fb_err = np.linalg.norm((p0 - p0_back).reshape(-1, 2), axis=1)
                good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 1.5)
                pts0 = p0[good].reshape(-1, 2)
                pts1 = p1[good].reshape(-1, 2)
                if len(pts0) >= 6:
                    hom, _ = cv2.findHomography(pts0, pts1, cv2.RANSAC, 1.5)
                    if hom is not None:
                        warped = cv2.perspectiveTransform(curr_corners.reshape(1, -1, 2), hom).reshape(4, 2)
                        # Reject wildly distorted degenerate homographies.
                        area_new = cv2.contourArea(warped.astype(np.float32))
                        area_init = bw * bh
                        if 0.35 * area_init <= area_new <= 2.2 * area_init:
                            curr_corners = warped.astype(np.float32)

        corners_per_frame.append(curr_corners.copy())
        ok_pnp, rvec_next, tvec_next = cv2.solvePnP(
            obj_3d,
            curr_corners.astype(np.float64),
            cam_mtx,
            None,
            rvec.copy(),
            tvec.copy(),
            True,
            cv2.SOLVEPNP_ITERATIVE,
        )
        if ok_pnp:
            rvec, tvec = rvec_next, tvec_next
        rmat, _ = cv2.Rodrigues(rvec)
        grad_zx[i] = float(rmat[2, 0])
        grad_zy[i] = float(rmat[2, 1])
        z_depth[i] = float(tvec[2, 0])

    # High-pass angular deflection preserves signed torque direction at impact.
    lp_sigma = max(1.8, fps * 0.16)
    hp_zx = grad_zx - gaussian_filter1d(grad_zx, sigma=lp_sigma)
    hp_zy = grad_zy - gaussian_filter1d(grad_zy, sigma=lp_sigma)
    hp_z = z_depth - gaussian_filter1d(z_depth, sigma=lp_sigma)

    # Zero-baseline bandpass signals ensure quiet center-key taps stand out above MAD noise.
    bp_zx = np.abs(_safe_bandpass(grad_zx, fps, low_hz=2.8, high_hz=14.0))
    bp_zy = np.abs(_safe_bandpass(grad_zy, fps, low_hz=2.8, high_hz=14.0))
    bp_z = np.abs(_safe_bandpass(z_depth, fps, low_hz=2.8, high_hz=14.0))

    roll_vel = np.gradient(grad_zx) * fps
    pitch_vel = np.gradient(grad_zy) * fps

    def _norm(arr: np.ndarray) -> np.ndarray:
        scale = float(np.percentile(np.abs(arr), 95)) + 1e-6
        return np.abs(arr) / scale

    torque_mag = np.hypot(hp_zx, hp_zy)
    bp_torque = np.hypot(bp_zx, bp_zy)
    impulse_env = (
        0.45 * _norm(bp_torque)
        + 0.35 * _norm(shake_energy[:n] if len(shake_energy) >= n else np.zeros(n))
        + 0.45 * _norm(bp_z)
    )
    impulse_env = gaussian_filter1d(impulse_env, sigma=max(0.7, fps * 0.02)).astype(np.float32)

    peaks = detect_impulse_peaks(impulse_env, fps, min_gap_s=0.11, rel_height=0.06)
    # Suppress bandpass spring-back ringing lobes within 0.17s after a much stronger peak.
    filtered_peaks: list[int] = []
    min_echo_frames = int(round(0.17 * fps))
    for p in peaks:
        if filtered_peaks and (int(p) - filtered_peaks[-1]) <= min_echo_frames:
            if float(impulse_env[p]) < 0.48 * float(impulse_env[filtered_peaks[-1]]):
                continue
        filtered_peaks.append(int(p))
    peaks = np.array(filtered_peaks, dtype=np.int64)

    if len(peaks) == 0:
        return PhoneTrace(
            taps=[],
            pitch_vel=pitch_vel.astype(np.float32),
            roll_vel=roll_vel.astype(np.float32),
            recoil_z=hp_z.astype(np.float32),
            impulse_env=impulse_env,
            corners_per_frame=corners_per_frame,
            roi=roi,
        )

    # Sample signed deflection torque in a 1-frame window around each impulse peak.
    raw_rx: list[float] = []
    raw_py: list[float] = []
    for p in peaks:
        lo, hi = max(0, p - 1), min(n, p + 2)
        sub_idx = lo + int(np.argmax(torque_mag[lo:hi]))
        # Sign physics:
        # Both direct & opposite views share +grad_zx => user's RIGHT (+x_kbd).
        # Opposite view flips Z push along vertical Y axis => negate grad_zy for user's Y.
        rx = float(hp_zx[sub_idx])
        py = float(-hp_zy[sub_idx]) if viewpoint in ("opposite", "auto") else float(hp_zy[sub_idx])
        raw_rx.append(rx)
        raw_py.append(py)

    rx_arr = np.array(raw_rx, dtype=np.float64)
    py_arr = np.array(raw_py, dtype=np.float64)

    # Calibrate horizontal scale symmetrically around zero torque (center of phone).
    rx_scale = max(float(np.percentile(np.abs(rx_arr), 94)) * 1.08, 1e-4)
    # Calibrate vertical keyboard span from top-row (0.16) to bottom/spacebar (0.90).
    py_lo = float(np.percentile(py_arr, 5))
    py_hi = float(np.percentile(py_arr, 95))
    py_span = max(py_hi - py_lo, 1e-4)

    taps: list[TapObservation] = []
    for idx, p in enumerate(peaks):
        nx = float(np.clip(0.5 + 0.44 * (rx_arr[idx] / rx_scale), 0.04, 0.96))
        if py_span < 5e-4:
            ny = 0.44
        else:
            ny = float(np.clip(0.16 + 0.76 * (py_arr[idx] - py_lo) / py_span, 0.10, 0.95))
        taps.append(
            TapObservation(
                frame_idx=int(p),
                timestamp_s=round(float(p) / fps, 4),
                norm_x=nx,
                norm_y=ny,
                sigma_x=0.16,
                sigma_y=0.26,
                source="phone_torque",
                finger_id="thumb",
                impulse_strength=float(impulse_env[p]),
            )
        )

    return PhoneTrace(
        taps=taps,
        pitch_vel=pitch_vel.astype(np.float32),
        roll_vel=roll_vel.astype(np.float32),
        recoil_z=hp_z.astype(np.float32),
        impulse_env=impulse_env,
        corners_per_frame=corners_per_frame,
        roi=roi,
    )
