"""Physics-based silent video generators for testing & interactive demos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .handwriting.recognizer import _POLYLINE_GLYPHS
from .keyboard_layout import QWERTY_KEYS


def _make_textured_background(w: int, h: int, seed: int = 42) -> np.ndarray:
    """Create a realistic textured desk/room background for background stabilization."""
    rng = np.random.default_rng(seed)
    bg = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    # Subtle desk surface texture & corner features along perimeter.
    for _ in range(140):
        x = int(rng.integers(12, w - 12))
        y = int(rng.integers(12, h - 12))
        r = int(rng.integers(2, 6))
        c = int(rng.integers(55, 95))
        cv2.circle(bg, (x, y), r, (c, c + 4, c + 8), -1)
    cv2.line(bg, (0, int(h * 0.72)), (w, int(h * 0.72)), (65, 70, 78), 2)
    return bg


def _apply_camera_shake(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = frame.shape[:2]
    mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(frame, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def generate_phone_typing_video(
    text: str,
    out_path: str | Path,
    fps: float = 60.0,
    opposite: bool = True,
    camera_shake_px: float = 0.8,
    width: int = 480,
    height: int = 480,
) -> Path:
    """Synthesize a silent video of handheld smartphone typing (6-DoF torque + shake)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bg = _make_textured_background(width, height, seed=7)
    rng = np.random.default_rng(101)

    # Textured smartphone backplate (texture lets optical flow + solvePnP lock cleanly).
    pw, ph = 150, 310
    phone_tex = np.full((ph, pw, 3), (58, 64, 76), dtype=np.uint8)
    cv2.rectangle(phone_tex, (2, 2), (pw - 3, ph - 3), (120, 130, 145), 3)
    # Camera island & logo markings.
    cv2.rectangle(phone_tex, (14, 14), (66, 68), (28, 30, 36), -1)
    cv2.circle(phone_tex, (30, 30), 9, (90, 105, 125), 2)
    cv2.circle(phone_tex, (30, 52), 9, (90, 105, 125), 2)
    cv2.circle(phone_tex, (52, 41), 6, (180, 190, 200), -1)
    cv2.circle(phone_tex, (pw // 2, int(ph * 0.44)), 14, (95, 105, 120), 2)
    for _ in range(90):
        px = int(rng.integers(10, pw - 10))
        py = int(rng.integers(75, ph - 10))
        cv2.circle(phone_tex, (px, py), 2, (82, 90, 105), -1)

    chars = [c for c in text.lower() if c in QWERTY_KEYS]
    step_s = 0.28
    lead_s = 0.35
    total_s = lead_s + len(chars) * step_s + 0.45
    n_frames = int(round(total_s * fps))

    # 3D phone corner geometry centered at origin.
    aspect = ph / float(pw)
    obj_3d = np.array(
        [
            [-0.5, -0.5 * aspect, 0.0],
            [0.5, -0.5 * aspect, 0.0],
            [0.5, 0.5 * aspect, 0.0],
            [-0.5, 0.5 * aspect, 0.0],
        ],
        dtype=np.float64,
    )
    focal = 1.25 * float(max(width, height))
    cam_mtx = np.array(
        [[focal, 0.0, width * 0.5], [0.0, focal, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    z0 = focal / float(pw)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))

    src_corners = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], dtype=np.float32)

    for f in range(n_frames):
        t = f / fps
        # Slow natural posture sway.
        pitch_rad = 0.015 * np.sin(2.0 * np.pi * 0.35 * t)
        roll_rad = 0.012 * np.cos(2.0 * np.pi * 0.28 * t)
        tz_offset = 0.0

        for idx, ch in enumerate(chars):
            t_tap = lead_s + idx * step_s
            dt = t - t_tap
            if 0.0 <= dt <= 0.16:
                # Smooth damped impulse envelope peaking ~35ms after impact.
                env = (dt / 0.035) * np.exp(1.0 - dt / 0.035)
                spec = QWERTY_KEYS[ch]
                # Map keyboard [0..1] to torque around phone grip pivot (above top keyboard row):
                # Roll around Y: R[2,0] positive when user taps right (same sign in opposite & direct).
                roll_target = (spec.x - 0.5) * 0.28
                # Pitch around X: in opposite view, pushing user's bottom (+y) toward camera gives R[2,1] < 0.
                pitch_target = (spec.y - 0.12) * 0.24
                if opposite:
                    roll_rad += roll_target * env
                    pitch_rad -= pitch_target * env
                    tz_offset -= 0.14 * env
                else:
                    roll_rad += roll_target * env
                    pitch_rad += pitch_target * env
                    tz_offset += 0.14 * env

        # Construct rotation matrix with exact R[2, 0] ~ roll_rad, R[2, 1] ~ pitch_rad.
        rx_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(pitch_rad), -np.sin(pitch_rad)],
                [0.0, np.sin(pitch_rad), np.cos(pitch_rad)],
            ],
            dtype=np.float64,
        )
        ry_mat = np.array(
            [
                [np.cos(roll_rad), 0.0, -np.sin(roll_rad)],
                [0.0, 1.0, 0.0],
                [np.sin(roll_rad), 0.0, np.cos(roll_rad)],
            ],
            dtype=np.float64,
        )
        rmat = rx_mat @ ry_mat
        rvec, _ = cv2.Rodrigues(rmat)
        tvec = np.array([[0.0], [0.0], [z0 + tz_offset]], dtype=np.float64)

        proj, _ = cv2.projectPoints(obj_3d, rvec, tvec, cam_mtx, None)
        dst_corners = proj.reshape(4, 2).astype(np.float32)

        hom = cv2.getPerspectiveTransform(src_corners, dst_corners)
        frame = bg.copy()
        warped_phone = cv2.warpPerspective(phone_tex, hom, (width, height))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, dst_corners.astype(np.int32), 255)
        frame[mask > 0] = warped_phone[mask > 0]

        # Add handheld camera shake so stabilizer is genuinely exercised.
        if camera_shake_px > 0:
            cdx = float(rng.normal(0.0, camera_shake_px))
            cdy = float(rng.normal(0.0, camera_shake_px))
            frame = _apply_camera_shake(frame, cdx, cdy)

        writer.write(frame)

    writer.release()
    return out


def generate_keyboard_typing_video(
    text: str,
    out_path: str | Path,
    fps: float = 60.0,
    opposite: bool = True,
    camera_shake_px: float = 0.5,
    width: int = 480,
    height: int = 360,
) -> Path:
    """Synthesize a silent video of finger taps + subtle surface micro-shake."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bg = _make_textured_background(width, height, seed=19)
    rng = np.random.default_rng(202)

    chars = [c for c in text.lower() if c in QWERTY_KEYS]
    step_s = 0.26
    lead_s = 0.35
    total_s = lead_s + len(chars) * step_s + 0.40
    n_frames = int(round(total_s * fps))

    kx0, ky0, kw, kh = 90, 110, 300, 140
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))

    # Track moving finger marker cleanly across keys.
    cur_nx, cur_ny = 0.5, 0.44
    for f in range(n_frames):
        t = f / fps
        frame = bg.copy()

        # Subtle laptop chassis micro-vibration on impact.
        shake_dy = 0.0
        target_nx, target_ny = cur_nx, cur_ny
        tap_dip = 0.0

        for idx, ch in enumerate(chars):
            t_tap = lead_s + idx * step_s
            spec = QWERTY_KEYS[ch]
            if t_tap - 0.14 <= t <= t_tap + 0.12:
                # Move smoothly to target key before impact.
                alpha = float(np.clip((t - (t_tap - 0.14)) / 0.11, 0.0, 1.0))
                target_nx = (1 - alpha) * cur_nx + alpha * spec.x
                target_ny = (1 - alpha) * cur_ny + alpha * spec.y
                if t >= t_tap:
                    cur_nx, cur_ny = spec.x, spec.y
            dt = t - t_tap
            if 0.0 <= dt <= 0.11:
                env = np.sin(np.pi * dt / 0.11)
                tap_dip = 12.0 * env
                shake_dy = 1.6 * np.sin(2.0 * np.pi * 11.0 * dt) * np.exp(-dt * 18.0)

        # Draw laptop/keyboard silhouette with subtle unlabelled chassis texture (no visible letters!).
        kbd_y = int(round(ky0 + shake_dy))
        cv2.rectangle(frame, (kx0, kbd_y), (kx0 + kw, kbd_y + kh), (48, 52, 60), -1)
        cv2.rectangle(frame, (kx0, kbd_y), (kx0 + kw, kbd_y + kh), (82, 90, 102), 2)
        for gx in range(kx0 + 18, kx0 + kw - 12, 26):
            cv2.line(frame, (gx, kbd_y + 10), (gx, kbd_y + kh - 10), (58, 63, 72), 1)
        for gy in range(kbd_y + 24, kbd_y + kh - 12, 28):
            cv2.line(frame, (kx0 + 12, gy), (kx0 + kw - 12, gy), (58, 63, 72), 1)

        img_nx = (1.0 - target_nx) if opposite else target_nx
        img_ny = (1.0 - target_ny) if opposite else target_ny
        fx = int(round(kx0 + 24 + img_nx * (kw - 48)))
        fy = int(round(kbd_y + 20 + img_ny * (kh - 40) + tap_dip))

        # Draw textured fingertip / knuckle indicator moving & dipping at tap frames.
        cv2.circle(frame, (fx, fy), 12, (185, 148, 128), -1)
        cv2.circle(frame, (fx, fy), 12, (220, 185, 165), 2)
        cv2.circle(frame, (fx - 2, fy - 2), 3, (145, 110, 95), -1)

        if camera_shake_px > 0:
            frame = _apply_camera_shake(
                frame,
                float(rng.normal(0.0, camera_shake_px)),
                float(rng.normal(0.0, camera_shake_px)),
            )
        writer.write(frame)

    writer.release()
    return out


def generate_pencil_writing_video(
    text: str,
    out_path: str | Path,
    fps: float = 30.0,
    opposite: bool = True,
    hide_ink: bool = True,
    camera_shake_px: float = 0.4,
    width: int = 520,
    height: int = 360,
) -> Path:
    """Synthesize a silent video of pencil shaft writing a word (ink hidden by default!)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bg = _make_textured_background(width, height, seed=31)
    rng = np.random.default_rng(303)

    clean = [c for c in text.lower() if c in _POLYLINE_GLYPHS or c == " "]
    if not clean:
        clean = list("hello")

    # Build continuous trajectory (x, y, pen_down) in canonical upright page coordinates.
    pts_x: list[float] = []
    pts_y: list[float] = []
    pen_flags: list[bool] = []

    cursor_x = 0.0
    char_w = 34.0
    char_h = 46.0
    samples_per_seg = 5

    def _add_jump(x0: float, y0: float, x1: float, y1: float, steps: int = 3) -> None:
        for s in range(1, steps + 1):
            a = s / float(steps + 1)
            pts_x.append(x0 + a * (x1 - x0))
            pts_y.append(y0 + a * (y1 - y0))
            pen_flags.append(False)

    last_x, last_y = 0.0, char_h * 0.5
    for ch in clean:
        if ch == " ":
            next_x = cursor_x + char_w * 0.85
            _add_jump(last_x, last_y, next_x, char_h * 0.5, steps=4)
            cursor_x = next_x
            last_x = next_x
            continue

        strokes = _POLYLINE_GLYPHS[ch]
        for stroke in strokes:
            sx0 = cursor_x + stroke[0][0] * char_w
            sy0 = stroke[0][1] * char_h
            if pts_x:
                _add_jump(last_x, last_y, sx0, sy0, steps=3)
            pts_x.append(sx0)
            pts_y.append(sy0)
            pen_flags.append(True)
            for p_idx in range(1, len(stroke)):
                px0 = cursor_x + stroke[p_idx - 1][0] * char_w
                py0 = stroke[p_idx - 1][1] * char_h
                px1 = cursor_x + stroke[p_idx][0] * char_w
                py1 = stroke[p_idx][1] * char_h
                dist = float(np.hypot(px1 - px0, py1 - py0))
                n_sub = max(2, int(round(dist / 7.5)) + samples_per_seg // 2)
                for s in range(1, n_sub + 1):
                    a = s / float(n_sub)
                    pts_x.append(px0 + a * (px1 - px0))
                    pts_y.append(py0 + a * (py1 - py0))
                    pen_flags.append(True)
            last_x, last_y = pts_x[-1], pts_y[-1]
        cursor_x += char_w * 1.28

    # Center writing path inside video frame (flip 180 deg if opposite tabletop view).
    arr_x = np.array(pts_x, dtype=np.float64)
    arr_y = np.array(pts_y, dtype=np.float64)
    arr_x -= np.mean(arr_x)
    arr_y -= np.mean(arr_y)
    if opposite:
        arr_x = -arr_x
        arr_y = -arr_y
    arr_x += width * 0.5
    arr_y += height * 0.58

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))

    # Draw blank white paper card on desk (no ink shown when hide_ink=True).
    paper_rect = (45, 70, width - 45, height - 35)
    trail: list[tuple[int, int]] = []

    for i in range(len(arr_x)):
        frame = bg.copy()
        cv2.rectangle(frame, (paper_rect[0], paper_rect[1]), (paper_rect[2], paper_rect[3]), (232, 232, 226), -1)

        tx, ty = float(arr_x[i]), float(arr_y[i])
        if not hide_ink and pen_flags[i]:
            trail.append((int(round(tx)), int(round(ty))))
            if len(trail) >= 2:
                cv2.polylines(frame, [np.array(trail, dtype=np.int32).reshape(-1, 1, 2)], False, (45, 45, 50), 2)

        # Draw rigid yellow pencil shaft tilted upward (tip hidden under grip in opposite view!).
        # Geometry: P_tip = P_grip + 0.35 * (P_grip - P_top) => P_grip = P_tip - v, P_top = P_grip - v / 0.35
        shaft_dx, shaft_dy = 16.0, -58.0
        grip_x, grip_y = tx - shaft_dx * 0.28, ty - shaft_dy * 0.28
        top_x, top_y = grip_x - shaft_dx, grip_y - shaft_dy

        p_top = (int(round(top_x)), int(round(top_y)))
        p_grip = (int(round(grip_x)), int(round(grip_y)))

        # Pencil body + ferrule + eraser markings for crisp optical flow tracking.
        cv2.line(frame, p_top, p_grip, (40, 195, 240), 7, cv2.LINE_AA)
        cv2.circle(frame, p_top, 5, (150, 130, 220), -1)  # Eraser
        cv2.circle(frame, p_grip, 8, (185, 148, 128), -1)  # Finger grip
        if not hide_ink:
            cv2.line(frame, p_grip, (int(round(tx)), int(round(ty))), (70, 70, 75), 3, cv2.LINE_AA)

        if camera_shake_px > 0:
            frame = _apply_camera_shake(
                frame,
                float(rng.normal(0.0, camera_shake_px)),
                float(rng.normal(0.0, camera_shake_px)),
            )
        writer.write(frame)

    writer.release()
    return out
