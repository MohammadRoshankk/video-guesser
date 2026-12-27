"""Video loading and background homography stabilization to isolate target micro-shake."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass
class VideoData:
    frames_bgr: list[np.ndarray]
    frames_gray: list[np.ndarray]
    fps: float
    width: int
    height: int

    @property
    def frame_count(self) -> int:
        return len(self.frames_bgr)


def load_video_frames(
    video_path: str,
    max_frames: int = 1800,
    max_side: int = 640,
) -> VideoData:
    """Read video frames into memory without audio, downscaling oversized HD/4K frames."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 30.0

    frames_bgr: list[np.ndarray] = []
    frames_gray: list[np.ndarray] = []
    while len(frames_bgr) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        fh, fw = frame.shape[:2]
        if max_side > 0 and max(fh, fw) > max_side:
            scale = float(max_side) / float(max(fh, fw))
            nw = max(16, int(round(fw * scale)) & ~1)
            nh = max(16, int(round(fh * scale)) & ~1)
            frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        frames_bgr.append(frame)
        frames_gray.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    if not frames_bgr:
        raise ValueError(f"Video contains no readable frames: {video_path}")

    h, w = frames_gray[0].shape[:2]
    return VideoData(frames_bgr=frames_bgr, frames_gray=frames_gray, fps=fps, width=w, height=h)


def _background_mask(
    shape: tuple[int, int],
    margin_ratio: float = 0.22,
    exclude_bottom_ratio: float = 0.0,
) -> np.ndarray:
    """Create a mask favoring static perimeter background over central subject."""
    h, w = shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    y1, y2 = int(h * margin_ratio), int(h * (1.0 - margin_ratio))
    x1, x2 = int(w * margin_ratio), int(w * (1.0 - margin_ratio))
    if y2 > y1 and x2 > x1:
        mask[y1:y2, x1:x2] = 0
    if exclude_bottom_ratio > 0.0:
        mask[int(h * (1.0 - exclude_bottom_ratio)) :, :] = 0
    return mask


_LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)


def _estimate_step_motion(
    prev_g: np.ndarray,
    curr_g: np.ndarray,
    mask: np.ndarray | None,
    fallback_mask: np.ndarray | None = None,
    allow_unmasked_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate partial-affine motion matrix and matched points from prev_g to curr_g."""
    pts = cv2.goodFeaturesToTrack(
        prev_g, maxCorners=200, qualityLevel=0.01, minDistance=12, mask=mask
    )
    if (pts is None or len(pts) < 12) and fallback_mask is not None:
        pts = cv2.goodFeaturesToTrack(
            prev_g, maxCorners=200, qualityLevel=0.01, minDistance=12, mask=fallback_mask
        )
    if (pts is None or len(pts) < 12) and allow_unmasked_fallback:
        pts = cv2.goodFeaturesToTrack(prev_g, maxCorners=250, qualityLevel=0.01, minDistance=12)

    if pts is None or len(pts) < 6:
        return None

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, pts, None, **_LK_PARAMS)
    if next_pts is None or status is None:
        return None

    valid = status.ravel() == 1
    p0 = pts[valid]
    p1 = next_pts[valid]
    if len(p0) < 6:
        return None

    mat, _ = cv2.estimateAffinePartial2D(
        p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if mat is None:
        return None
    return mat, p0


def estimate_background_transforms(frames_gray: list[np.ndarray]) -> list[np.ndarray]:
    """Estimate per-frame inverse rigid transforms mapping tracked points into frame-0 world coordinates."""
    n = len(frames_gray)
    ident = np.eye(3, dtype=np.float64)
    if n < 2:
        return [ident.copy() for _ in range(n)]

    h, w = frames_gray[0].shape[:2]
    upper_mask = _background_mask((h, w), margin_ratio=0.18, exclude_bottom_ratio=0.28)
    full_border_mask = _background_mask((h, w), margin_ratio=0.18, exclude_bottom_ratio=0.0)

    cum = np.eye(3, dtype=np.float64)
    inv_transforms: list[np.ndarray] = [ident.copy()]
    for i in range(1, n):
        est = _estimate_step_motion(
            frames_gray[i - 1],
            frames_gray[i],
            mask=upper_mask,
            fallback_mask=full_border_mask,
            allow_unmasked_fallback=False,
        )
        if est is not None:
            mat, p0 = est
            scale = float(np.hypot(mat[0, 0], mat[1, 0]))
            da = float(np.arctan2(mat[1, 0], mat[0, 0]))
            mu_x = float(np.mean(p0[:, 0, 0]))
            mu_y = float(np.mean(p0[:, 0, 1]))
            mu_next_x = float(mat[0, 0] * mu_x + mat[0, 1] * mu_y + mat[0, 2])
            mu_next_y = float(mat[1, 0] * mu_x + mat[1, 1] * mu_y + mat[1, 2])
            ca, sa = float(np.cos(da)), float(np.sin(da))
            dx = mu_next_x - (ca * mu_x - sa * mu_y)
            dy = mu_next_y - (sa * mu_x + ca * mu_y)
            if (
                0.95 <= scale <= 1.05
                and abs(dx) <= w * 0.15
                and abs(dy) <= h * 0.15
                and abs(da) <= 0.25
            ):
                step = np.array([[ca, -sa, dx], [sa, ca, dy], [0.0, 0.0, 1.0]], dtype=np.float64)
                cum = step @ cum
        # Inverse of SE(2) rigid transform [R, t; 0, 1] is [R^T, -R^T t; 0, 1].
        rot_t = cum[:2, :2].T
        inv = np.eye(3, dtype=np.float64)
        inv[:2, :2] = rot_t
        inv[:2, 2] = -(rot_t @ cum[:2, 2])
        inv_transforms.append(inv)
    return inv_transforms


def stabilize_frames(
    frames_bgr: list[np.ndarray],
    frames_gray: list[np.ndarray],
    fps: float = 30.0,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Cancel high-frequency camera shake via background partial-affine alignment.

    Returns (stabilized_bgr, stabilized_gray, camera_motion_px).
    """
    n = len(frames_bgr)
    if n < 2:
        return list(frames_bgr), list(frames_gray), np.zeros(n, dtype=np.float32)

    h, w = frames_gray[0].shape[:2]
    bg_mask = _background_mask((h, w))

    dx_arr = np.zeros(n, dtype=np.float64)
    dy_arr = np.zeros(n, dtype=np.float64)
    da_arr = np.zeros(n, dtype=np.float64)
    cam_motion = np.zeros(n, dtype=np.float32)

    for i in range(1, n):
        est = _estimate_step_motion(
            frames_gray[i - 1],
            frames_gray[i],
            mask=bg_mask,
            allow_unmasked_fallback=True,
        )
        if est is None:
            continue
        mat, _ = est
        dx = float(mat[0, 2])
        dy = float(mat[1, 2])
        da = float(np.arctan2(mat[1, 0], mat[0, 0]))

        # Guard against outlier jumps from tracking failure.
        if abs(dx) > w * 0.15 or abs(dy) > h * 0.15 or abs(da) > 0.25:
            continue

        dx_arr[i] = dx
        dy_arr[i] = dy
        da_arr[i] = da
        cam_motion[i] = float(np.hypot(dx, dy))

    if float(np.max(cam_motion)) < 0.02:
        return list(frames_bgr), list(frames_gray), cam_motion

    cum_x = np.cumsum(dx_arr)
    cum_y = np.cumsum(dy_arr)
    cum_a = np.cumsum(da_arr)

    smooth_win = max(5, int(round(fps * 0.6)) | 1)
    smooth_x = uniform_filter1d(cum_x, size=smooth_win, mode="nearest")
    smooth_y = uniform_filter1d(cum_y, size=smooth_win, mode="nearest")
    smooth_a = uniform_filter1d(cum_a, size=smooth_win, mode="nearest")

    diff_x = smooth_x - cum_x
    diff_y = smooth_y - cum_y
    diff_a = smooth_a - cum_a

    stab_bgr: list[np.ndarray] = []
    stab_gray: list[np.ndarray] = []
    cx, cy = w * 0.5, h * 0.5

    for i in range(n):
        ca = np.cos(diff_a[i])
        sa = np.sin(diff_a[i])
        tx = diff_x[i] + (1.0 - ca) * cx + sa * cy
        ty = diff_y[i] - sa * cx + (1.0 - ca) * cy
        warp = np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)

        sb = cv2.warpAffine(
            frames_bgr[i], warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        sg = cv2.warpAffine(
            frames_gray[i], warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        stab_bgr.append(sb)
        stab_gray.append(sg)

    return stab_bgr, stab_gray, cam_motion
