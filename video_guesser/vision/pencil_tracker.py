"""Rigid-body pencil/pen shaft tracking, tip extrapolation, and baseline rectification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..types import StrokePoint, Viewpoint
from .stabilizer import estimate_background_transforms

_HAND_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"


@dataclass
class PencilTrace:
    points: list[StrokePoint]
    rectified_points: list[StrokePoint]
    shaft_top: list[tuple[float, float]]
    shaft_grip: list[tuple[float, float]]
    baseline_angle_rad: float
    mirrored: bool
    speed_signal: np.ndarray


def _detect_initial_shaft(
    frames_gray: list[np.ndarray],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Locate initial (P_top, P_grip) of a moving slender pencil shaft, ignoring static borders."""
    n = len(frames_gray)
    h, w = frames_gray[0].shape[:2]

    # Use smoothed frames + peak per-pixel motion so sub-pixel paper-edge shimmer is ignored.
    blur_frames = [cv2.GaussianBlur(frames_gray[i], (5, 5), 0) for i in range(n)]
    peak_motion = np.zeros((h, w), dtype=np.float32)
    step = max(1, n // 20)
    for i in range(step, n, step):
        diff = cv2.absdiff(blur_frames[i - step], blur_frames[i]).astype(np.float32)
        peak_motion = np.maximum(peak_motion, diff)

    # Isolate the genuinely moving hand/pencil region from early frames as well.
    early_end = min(n - 1, max(3, int(round(n * 0.25))))
    early_motion = np.zeros((h, w), dtype=np.float32)
    for i in range(1, early_end + 1):
        early_motion = np.maximum(
            early_motion, cv2.absdiff(blur_frames[i - 1], blur_frames[i]).astype(np.float32)
        )

    motion_ref = early_motion if float(np.max(early_motion)) > 8.0 else peak_motion
    thresh = max(10.0, float(np.percentile(motion_ref, 99.0)) * 0.28)
    fg_mask = (motion_ref >= thresh).astype(np.uint8) * 255
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))

    max_shaft_len = int(min(h, w) * 0.45)
    min_shaft_len = max(16, int(min(h, w) * 0.05))

    best_line: tuple[float, float, float, float] | None = None
    best_score = -1.0
    for idx in range(min(6, n)):
        edges = cv2.Canny(cv2.GaussianBlur(frames_gray[idx], (3, 3), 0), 40, 130)
        masked_edges = cv2.bitwise_and(edges, fg_mask)
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1.0,
            theta=np.pi / 180.0,
            threshold=14,
            minLineLength=min_shaft_len,
            maxLineGap=8,
        )
        if lines is None:
            continue
        for ln in lines:
            x1, y1, x2, y2 = map(float, np.asarray(ln).reshape(-1)[:4])
            length = float(np.hypot(x2 - x1, y2 - y1))
            if not (min_shaft_len <= length <= max_shaft_len):
                continue
            # Sample motion along the line to reject static desk/paper borders.
            ts = np.linspace(0.0, 1.0, 7)
            s_vals = [
                float(motion_ref[int(np.clip(y1 + t * (y2 - y1), 0, h - 1)), int(np.clip(x1 + t * (x2 - x1), 0, w - 1))])
                for t in ts
            ]
            if float(np.median(s_vals)) < thresh * 0.5:
                continue
            score = length * float(np.mean(s_vals))
            if score > best_score:
                best_score = score
                best_line = (x1, y1, x2, y2)

    if best_line is not None:
        x1, y1, x2, y2 = best_line
        if y1 <= y2:
            return (x1, y1), (x2, y2)
        return (x2, y2), (x1, y1)

    # Fallback: PCA axis of early high-motion cluster.
    ys, xs = np.where(fg_mask > 0)
    if len(xs) >= 12:
        pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
        mean = np.mean(pts, axis=0)
        cov = np.cov((pts - mean).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        span = float(np.clip(np.sqrt(max(eigvals)) * 1.4, 18.0, float(max_shaft_len)))
        p_a = mean - axis * span * 0.5
        p_b = mean + axis * span * 0.5
        if p_a[1] <= p_b[1]:
            return (float(p_a[0]), float(p_a[1])), (float(p_b[0]), float(p_b[1]))
        return (float(p_b[0]), float(p_b[1])), (float(p_a[0]), float(p_a[1]))

    return (w * 0.5, h * 0.42), (w * 0.5, h * 0.55)


def _track_patch_point(
    prev_g: np.ndarray,
    curr_g: np.ndarray,
    pt: tuple[float, float],
    patch_radius: int = 24,
) -> tuple[float, float]:
    """Track a local texture cluster around `pt` via median LK optical flow."""
    h, w = prev_g.shape[:2]
    cx, cy = pt
    x1 = max(0, int(cx - patch_radius))
    y1 = max(0, int(cy - patch_radius))
    x2 = min(w, int(cx + patch_radius))
    y2 = min(h, int(cy + patch_radius))

    if x2 - x1 < 8 or y2 - y1 < 8:
        return pt

    mask = np.zeros_like(prev_g, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    feats = cv2.goodFeaturesToTrack(prev_g, maxCorners=24, qualityLevel=0.01, minDistance=3, mask=mask)
    if feats is None or len(feats) < 3:
        # Dense 3x3 micro-grid fallback around point.
        xs = np.linspace(max(2, cx - 8), min(w - 3, cx + 8), 3)
        ys = np.linspace(max(2, cy - 8), min(h - 3, cy + 8), 3)
        gx, gy = np.meshgrid(xs, ys)
        feats = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32).reshape(-1, 1, 2)

    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        prev_g,
        curr_g,
        feats,
        None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
    )
    if p1 is None or st is None:
        return pt
    good = st.ravel() == 1
    if not np.any(good):
        return pt

    disp = (p1[good] - feats[good]).reshape(-1, 2)
    dx = float(np.median(disp[:, 0]))
    dy = float(np.median(disp[:, 1]))
    return (float(np.clip(cx + dx, 0, w - 1)), float(np.clip(cy + dy, 0, h - 1)))


def _detect_hand_anchor(frames_bgr: list[np.ndarray]) -> tuple[int, float, float] | None:
    """Locate a clear writing hand pinch-grip `(frame_idx, grip_x, grip_y)` via MediaPipe."""
    if not _HAND_MODEL_PATH.exists() or len(frames_bgr) < 20:
        return None
    try:
        import os

        os.environ.setdefault("MPLCONFIGDIR", "/tmp")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        return None

    n = len(frames_bgr)
    h, w = frames_bgr[0].shape[:2]
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(_HAND_MODEL_PATH)),
        num_hands=1,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )
    lo = min(n - 1, max(0, int(round(n * 0.05))))
    hi = min(n - 1, max(lo + 1, int(round(n * 0.45))))
    with mp_vision.HandLandmarker.create_from_options(opts) as det:
        for idx in np.linspace(lo, hi, min(14, hi - lo + 1), dtype=int):
            rgb = cv2.cvtColor(frames_bgr[int(idx)], cv2.COLOR_BGR2RGB)
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.hand_landmarks:
                lm = res.hand_landmarks[0]
                gx = 0.5 * (lm[8].x + lm[4].x) * w
                gy = 0.5 * (lm[8].y + lm[4].y) * h
                if 0.05 * w <= gx <= 0.95 * w and 0.15 * h <= gy <= 0.96 * h:
                    return int(idx), float(gx), float(gy)
    return None


def _find_moving_cap(
    frames_bgr: list[np.ndarray],
    fg_mask: np.ndarray,
    ref_idx: int,
    search_box: tuple[int, int, int, int] | None = None,
    motion_map: np.ndarray | None = None,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Locate a compact colored pen cap/tip inside the moving foreground mask at `ref_idx`."""
    h, w = fg_mask.shape[:2]
    hsv = cv2.cvtColor(frames_bgr[ref_idx], cv2.COLOR_BGR2HSV)
    # High saturation + moderate/high brightness excludes dark t-shirt logos and gray paper.
    sat_mask = ((hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 75)).astype(np.uint8) * 255
    moving_sat = cv2.bitwise_and(sat_mask, fg_mask)
    if search_box is not None:
        sx1, sy1, sx2, sy2 = search_box
        roi_mask = np.zeros_like(moving_sat)
        roi_mask[max(0, sy1) : min(h, sy2), max(0, sx1) : min(w, sx2)] = 255
        moving_sat = cv2.bitwise_and(moving_sat, roi_mask)
    moving_sat = cv2.morphologyEx(moving_sat, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    num, lbl, stats, cents = cv2.connectedComponentsWithStats(moving_sat)
    best_k = -1
    best_score = -1.0
    min_a = max(12, int(h * w * 0.00005))
    max_a = int(h * w * 0.015)
    for k in range(1, num):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        if not (min_a <= area <= max_a):
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect > 5.0:
            continue
        mot_boost = 1.0 + (float(np.mean(motion_map[lbl == k])) if motion_map is not None else 0.0)
        vert_boost = 1.4 if bh >= bw else 0.75
        sc = float(area) * mot_boost * vert_boost
        if sc > best_score:
            best_score = sc
            best_k = k

    if best_k < 0:
        return None

    cx, cy = float(cents[best_k][0]), float(cents[best_k][1])
    ys, xs = np.where(lbl == best_k)
    if len(xs) < 6:
        return None
    pts = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    cov = np.cov((pts - pts.mean(axis=0)).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, int(np.argmax(eigvals))]
    if axis[1] < 0:
        axis = -axis
    shaft_step = max(22.0, float(min(h, w) * 0.14))
    p_grip = (
        float(np.clip(cx + axis[0] * shaft_step, 0, w - 1)),
        float(np.clip(cy + axis[1] * shaft_step, 0, h - 1)),
    )
    return (cx, cy), p_grip


def _track_with_template(
    frames_bgr: list[np.ndarray],
    frames_gray: list[np.ndarray],
    start_idx: int,
    start_pt: tuple[float, float],
    half_box: int = 16,
    search_radius: int = 24,
) -> list[tuple[float, float]]:
    """Track a point forward and backward using BGR template matching + LK fallback."""
    n = len(frames_gray)
    h, w = frames_gray[0].shape[:2]
    ix, iy = int(round(start_pt[0])), int(round(start_pt[1]))
    x1 = max(0, ix - half_box)
    y1 = max(0, iy - half_box)
    x2 = min(w, ix + half_box)
    y2 = min(h, iy + half_box)
    tmpl = frames_bgr[start_idx][y1:y2, x1:x2].copy()
    has_tmpl = tmpl.shape[0] >= 8 and tmpl.shape[1] >= 8

    pts: list[tuple[float, float]] = [start_pt for _ in range(n)]
    pts[start_idx] = start_pt

    for seq, prev_step in [(range(start_idx + 1, n), -1), (range(start_idx - 1, -1, -1), +1)]:
        for i in seq:
            prev_i = i + prev_step
            px, py = pts[prev_i]
            lk_pt = _track_patch_point(frames_gray[prev_i], frames_gray[i], (px, py))

            if has_tmpl:
                sx1 = max(0, int(round(px - half_box - search_radius)))
                sy1 = max(0, int(round(py - half_box - search_radius)))
                sx2 = min(w, int(round(px + half_box + search_radius)))
                sy2 = min(h, int(round(py + half_box + search_radius)))
                patch = frames_bgr[i][sy1:sy2, sx1:sx2]
                if patch.shape[0] > tmpl.shape[0] and patch.shape[1] > tmpl.shape[1]:
                    res = cv2.matchTemplate(patch, tmpl, cv2.TM_CCOEFF_NORMED)
                    _, mv, _, ml = cv2.minMaxLoc(res)
                    if mv >= 0.55:
                        tx = float(sx1 + ml[0] + tmpl.shape[1] * 0.5)
                        ty = float(sy1 + ml[1] + tmpl.shape[0] * 0.5)
                        pts[i] = (0.8 * tx + 0.2 * lk_pt[0], 0.8 * ty + 0.2 * lk_pt[1])
                        continue
            pts[i] = lk_pt
    return pts


def _rectify_strokes(
    points: list[StrokePoint],
    viewpoint: Viewpoint,
    selfie_mirror: bool = False,
) -> tuple[list[StrokePoint], float, bool]:
    """Rotate & un-mirror trajectory using macro-drift baseline alignment."""
    raw_active = [p for p in points if p.pen_down]
    if len(raw_active) < 4:
        raw_active = points
    should_mirror = False
    if selfie_mirror and len(raw_active) >= 2:
        rts = np.array([p.timestamp_s for p in raw_active], dtype=np.float64)
        rxs = np.array([p.x for p in raw_active], dtype=np.float64)
        rtc = rts - np.mean(rts)
        r_vx = float(np.sum(rtc * (rxs - np.mean(rxs))) / (float(np.sum(rtc ** 2)) + 1e-8))
        # Front-camera opposite-view clips are already mirrored into left-to-right (+vx) in pixels;
        # only apply horizontal negation when raw X actually progresses right-to-left.
        should_mirror = r_vx <= 0.5

    work = [
        StrokePoint(
            frame_idx=p.frame_idx,
            timestamp_s=p.timestamp_s,
            x=-p.x if should_mirror else p.x,
            y=p.y,
            pen_down=p.pen_down,
            confidence=p.confidence,
        )
        for p in points
    ]
    active = [p for p in work if p.pen_down]
    if len(active) < 4:
        active = work
    if len(active) < 2:
        return work, 0.0, False

    ts = np.array([p.timestamp_s for p in active], dtype=np.float64)
    xs = np.array([p.x for p in active], dtype=np.float64)
    ys = np.array([p.y for p in active], dtype=np.float64)

    # Fit linear progression over time to detect writing baseline vector (dx/dt, dy/dt).
    t_centered = ts - np.mean(ts)
    denom = float(np.sum(t_centered ** 2)) + 1e-8
    vx = float(np.sum(t_centered * (xs - np.mean(xs))) / denom)
    vy = float(np.sum(t_centered * (ys - np.mean(ys))) / denom)

    angle = float(np.arctan2(vy, vx)) if np.hypot(vx, vy) > 1e-4 else 0.0
    auto_opposite = vx < -0.5
    is_opposite = (viewpoint == "opposite") or (viewpoint == "auto" and auto_opposite)

    # Rotate smoothly when horizontal line progression dominates; avoid 90-deg sideways flips
    # on multi-line or vertically oscillating clips.
    if abs(vx) >= 1.2 * abs(vy):
        rot_angle = -angle
    else:
        rot_angle = np.pi if is_opposite else 0.0
    ca, sa = np.cos(rot_angle), np.sin(rot_angle)

    cx = float(np.mean([p.x for p in work]))
    cy = float(np.mean([p.y for p in work]))

    rectified: list[StrokePoint] = []
    for p in work:
        dx = p.x - cx
        dy = p.y - cy
        rx = dx * ca - dy * sa
        ry = dx * sa + dy * ca
        rectified.append(
            StrokePoint(
                frame_idx=p.frame_idx,
                timestamp_s=p.timestamp_s,
                x=float(rx),
                y=float(ry),
                pen_down=p.pen_down,
                confidence=p.confidence,
            )
        )

    return rectified, angle, is_opposite


def extract_pencil_trajectory(
    frames_gray: list[np.ndarray],
    fps: float,
    viewpoint: Viewpoint = "auto",
    tip_extrapolation_alpha: float | None = None,
    frames_bgr: list[np.ndarray] | None = None,
    selfie_mirror: bool = False,
) -> PencilTrace:
    """Track rigid pencil shaft, extrapolate occluded tip, and segment pen-down strokes."""
    n = len(frames_gray)
    h, w = frames_gray[0].shape[:2]

    # Try hand-anchored + local-motion template tracking on multi-second clips.
    cap_match: tuple[tuple[float, float], tuple[float, float]] | None = None
    ref_idx = min(n - 1, max(0, int(round(n * 0.14)))) if n > 120 else 0
    if frames_bgr is not None and n > 90:
        hand_anchor = _detect_hand_anchor(frames_bgr)
        search_box: tuple[int, int, int, int] | None = None
        if hand_anchor is not None:
            ref_idx, gx0, gy0 = hand_anchor
            search_box = (
                int(round(gx0 - 0.19 * w)),
                int(round(gy0 - 0.34 * h)),
                int(round(gx0 + 0.19 * w)),
                int(round(gy0 - 0.05 * h)),
            )

        # Compute motion strictly in a tight window around `ref_idx` so slow pans don't leak background.
        loc_mot = np.zeros((h, w), dtype=np.float32)
        for j in range(max(1, ref_idx - 7), min(n, ref_idx + 8)):
            b0 = cv2.GaussianBlur(frames_gray[j - 1], (5, 5), 0)
            b1 = cv2.GaussianBlur(frames_gray[j], (5, 5), 0)
            loc_mot = np.maximum(loc_mot, cv2.absdiff(b0, b1).astype(np.float32))
        m_thresh = max(5.0, float(np.percentile(loc_mot, 96.0)) * 0.35)
        fg_mask = (loc_mot >= m_thresh).astype(np.uint8) * 255
        fg_mask = cv2.dilate(fg_mask, np.ones((7, 7), dtype=np.uint8))

        cap_match = _find_moving_cap(
            frames_bgr,
            fg_mask,
            ref_idx=ref_idx,
            search_box=search_box,
            motion_map=loc_mot,
        )
        if cap_match is not None and hand_anchor is not None:
            cap_match = (cap_match[0], (hand_anchor[1], hand_anchor[2]))

    if tip_extrapolation_alpha is None:
        alpha = 0.35 if viewpoint == "opposite" else 0.12
    else:
        alpha = tip_extrapolation_alpha

    if cap_match is not None and frames_bgr is not None:
        p_top0, p_grip0 = cap_match
        half_b = max(12, int(round(min(h, w) * 0.032)))
        sr = max(18, int(round(min(h, w) * 0.055)))
        tops = _track_with_template(frames_bgr, frames_gray, ref_idx, p_top0, half_box=half_b, search_radius=sr)
        grips = _track_with_template(frames_bgr, frames_gray, ref_idx, p_grip0, half_box=half_b, search_radius=sr)
    else:
        p_top0, p_grip0 = _detect_initial_shaft(frames_gray)
        tops = [p_top0]
        grips = [p_grip0]
        init_len = max(12.0, float(np.hypot(p_grip0[0] - p_top0[0], p_grip0[1] - p_top0[1])))

        for i in range(1, n):
            nt = _track_patch_point(frames_gray[i - 1], frames_gray[i], tops[-1])
            ng = _track_patch_point(frames_gray[i - 1], frames_gray[i], grips[-1])
            dx_s, dy_s = ng[0] - nt[0], ng[1] - nt[1]
            cur_len = float(np.hypot(dx_s, dy_s))
            if cur_len > 1e-3 and (cur_len < 0.50 * init_len or cur_len > 2.2 * init_len):
                clamped_len = float(np.clip(cur_len, 0.50 * init_len, 2.2 * init_len))
                scale_s = clamped_len / cur_len
                ng = (nt[0] + dx_s * scale_s, nt[1] + dy_s * scale_s)
            tops.append(nt)
            grips.append(ng)

    # Subtract slow camera pan / roll so pen coordinates stay in a stationary page frame.
    inv_bg = estimate_background_transforms(frames_gray)
    tops = [
        (
            float(m[0, 0] * t[0] + m[0, 1] * t[1] + m[0, 2]),
            float(m[1, 0] * t[0] + m[1, 1] * t[1] + m[1, 2]),
        )
        for m, t in zip(inv_bg, tops)
    ]
    grips = [
        (
            float(m[0, 0] * g[0] + m[0, 1] * g[1] + m[0, 2]),
            float(m[1, 0] * g[0] + m[1, 1] * g[1] + m[1, 2]),
        )
        for m, g in zip(inv_bg, grips)
    ]

    tip_x = np.array([g[0] + alpha * (g[0] - t[0]) for t, g in zip(tops, grips)], dtype=np.float64)
    tip_y = np.array([g[1] + alpha * (g[1] - t[1]) for t, g in zip(tops, grips)], dtype=np.float64)

    # Light smoothing removes optical-flow sub-pixel noise while preserving letter corners.
    smooth_sig = max(0.6, fps * 0.02)
    tip_x = gaussian_filter1d(tip_x, sigma=smooth_sig)
    tip_y = gaussian_filter1d(tip_y, sigma=smooth_sig)

    vx = np.gradient(tip_x) * fps
    vy = np.gradient(tip_y) * fps
    speed = np.hypot(vx, vy)

    # Silent pen-down segmentation:
    # Filter stationary sub-pixel noise (< 0.25 px/frame) before estimating median writing speed.
    moving = speed[speed > max(2.5, 0.25 * fps)]
    med_speed = float(np.median(moving)) if len(moving) > 0 else max(8.0, 0.4 * fps)
    min_active = max(1.5, 0.16 * med_speed)
    max_stroke = max(min_active * 4.0, 2.2 * med_speed)

    points: list[StrokePoint] = []
    for i in range(n):
        pen_down = bool(min_active <= speed[i] <= max_stroke)
        points.append(
            StrokePoint(
                frame_idx=i,
                timestamp_s=round(float(i) / fps, 4),
                x=float(tip_x[i]),
                y=float(tip_y[i]),
                pen_down=pen_down,
                confidence=0.85 if pen_down else 0.5,
            )
        )

    rectified, angle, mirrored = _rectify_strokes(
        points, viewpoint=viewpoint, selfie_mirror=selfie_mirror
    )
    return PencilTrace(
        points=points,
        rectified_points=rectified,
        shaft_top=tops,
        shaft_grip=grips,
        baseline_angle_rad=angle,
        mirrored=mirrored,
        speed_signal=speed.astype(np.float32),
    )
