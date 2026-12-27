"""End-to-end silent video-to-text analysis pipeline and annotated video renderer."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .handwriting.recognizer import decode_pencil_strokes, render_virtual_ink_png
from .handwriting.trocr_ocr import is_trocr_cached
from .keyboard_layout import QWERTY_KEYS
from .language_decoder import decode_tap_observations
from .ml.ctc_model import DEFAULT_CTC_MODEL_PATH, predict_with_ctc
from .ml.features import extract_stroke_features
from .types import (
    AnalysisResult,
    FrameSignal,
    Mode,
    PredictionCandidate,
    StrokePoint,
    TapObservation,
    Viewpoint,
)
from .vision.hand_tracker import HandTrace, extract_keyboard_taps
from .vision.pencil_tracker import PencilTrace, extract_pencil_trajectory
from .vision.phone_tracker import PhoneTrace, detect_phone_roi, detect_phone_roi_with_score, extract_phone_taps
from .vision.shake import extract_shake_signal
from .vision.stabilizer import load_video_frames, stabilize_frames


def _encode_browser_mp4(frames_bgr: list[np.ndarray], fps: float, out_path: Path) -> str:
    """Write annotated frames to an H.264 browser-friendly silent MP4."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames_bgr[0].shape[:2]
    tmp_path = out_path.with_suffix(".raw.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, fps, (w, h))
    for frame in frames_bgr:
        writer.write(frame)
    writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(tmp_path),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists():
            tmp_path.unlink(missing_ok=True)
            return str(out_path)

    tmp_path.replace(out_path)
    return str(out_path)


def _auto_detect_mode(
    frames_gray: list[np.ndarray],
    shake_energy: np.ndarray,
    med_vx: np.ndarray,
    med_vy: np.ndarray,
) -> str:
    """Classify silent video into 'phone', 'keyboard', or 'pencil' via physical motion cues."""
    h, w = frames_gray[0].shape[:2]
    n = len(frames_gray)

    # 1. Check for strong rectangular rigid phone body with active impulse recoil.
    (rx1, ry1, rx2, ry2), rect_conf = detect_phone_roi_with_score(frames_gray)
    rw, rh = rx2 - rx1, ry2 - ry1
    aspect = max(rw, rh) / max(1.0, float(min(rw, rh)))
    area_frac = (rw * rh) / float(h * w)

    se = shake_energy.astype(np.float64)
    crest = float(np.percentile(se, 98) / (np.median(se) + 1e-6))

    # 2. Check for an elongated moving pencil shaft inside the fast-motion foreground mask.
    step = max(1, n // 12)
    peak_motion = np.zeros((h, w), dtype=np.float32)
    prev_b = cv2.GaussianBlur(frames_gray[0], (5, 5), 0)
    for i in range(step, n, step):
        curr_b = cv2.GaussianBlur(frames_gray[i], (5, 5), 0)
        peak_motion = np.maximum(peak_motion, cv2.absdiff(prev_b, curr_b).astype(np.float32))
        prev_b = curr_b

    m_thresh = max(10.0, float(np.percentile(peak_motion, 99.0)) * 0.28)
    fg = (peak_motion >= m_thresh).astype(np.uint8) * 255
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), dtype=np.uint8))

    min_len = max(16, int(min(h, w) * 0.05))
    max_len = int(min(h, w) * 0.45)
    shaft_hits = 0
    for idx in np.linspace(0, max(0, n - 1), min(5, n), dtype=int):
        edges = cv2.Canny(cv2.GaussianBlur(frames_gray[idx], (3, 3), 0), 40, 130)
        lines = cv2.HoughLinesP(
            cv2.bitwise_and(edges, fg),
            1.0,
            np.pi / 180.0,
            threshold=14,
            minLineLength=min_len,
            maxLineGap=8,
        )
        if lines is None:
            continue
        for ln in lines:
            x1, y1, x2, y2 = map(float, np.asarray(ln).reshape(-1)[:4])
            length = float(np.hypot(x2 - x1, y2 - y1))
            if not (min_len <= length <= max_len):
                continue
            ts = np.linspace(0.0, 1.0, 5)
            s_vals = [
                float(peak_motion[int(np.clip(y1 + t * (y2 - y1), 0, h - 1)), int(np.clip(x1 + t * (x2 - x1), 0, w - 1))])
                for t in ts
            ]
            if float(np.median(s_vals)) >= m_thresh * 0.5:
                shaft_hits += 1
                break

    active_frac = float(np.mean(se > (np.median(se) * 1.4 + 1e-4)))

    if rect_conf >= 1.0 and 1.4 <= aspect <= 2.55 and 0.02 <= area_frac <= 0.60 and rh > rw and crest >= 2.0:
        return "phone"
    if shaft_hits >= 2 and (active_frac > 0.25 or crest < 6.5):
        return "pencil"
    if shaft_hits >= 1 and float(np.max(np.hypot(med_vx, med_vy))) < 1.5:
        return "pencil"
    return "keyboard"


def _draw_overlay_hud(
    frame: np.ndarray,
    mode_label: str,
    viewpoint_label: str,
    best_guess: str,
    frame_idx: int,
    tap_lookup: dict[int, TapObservation],
    shake_val: float,
) -> np.ndarray:
    """Draw a subtle dark header HUD + tap event indicator onto a video frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 42), (18, 22, 30), thickness=-1)
    header = f"SILENT MODE: {mode_label.upper()} ({viewpoint_label}) | Guess: {best_guess or '...'}"
    cv2.putText(out, header[:72], (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA)

    # Shake meter bar at bottom left.
    bar_w = int(min(180, max(4, shake_val * 40)))
    cv2.rectangle(out, (10, h - 18), (190, h - 8), (35, 40, 50), -1)
    cv2.rectangle(out, (10, h - 18), (10 + bar_w, h - 8), (80, 220, 170), -1)

    for offset in range(-2, 3):
        tap = tap_lookup.get(frame_idx + offset)
        if tap is not None:
            key_lbl = tap.top_keys[0][0] if tap.top_keys else "?"
            disp = "SPACE" if key_lbl == " " else key_lbl.upper()
            cv2.rectangle(out, (w - 130, 50), (w - 10, 88), (24, 140, 110), -1)
            cv2.putText(
                out,
                f"TAP: {disp}",
                (w - 120, 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            break
    return out


def _annotate_frames(
    frames_bgr: list[np.ndarray],
    mode_detected: str,
    viewpoint_detected: str,
    predictions: list[PredictionCandidate],
    taps: list[TapObservation],
    shake_energy: np.ndarray,
    phone_trace: PhoneTrace | None = None,
    hand_trace: HandTrace | None = None,
    pencil_trace: PencilTrace | None = None,
) -> list[np.ndarray]:
    """Render tracked geometry (phone box, hand landmarks, pencil shaft/trail) onto video."""
    best_guess = predictions[0].text if predictions else ""
    tap_lookup = {t.frame_idx: t for t in taps}
    se_scale = float(np.percentile(shake_energy, 95)) + 1e-6

    annotated: list[np.ndarray] = []
    trail: list[tuple[int, int]] = []

    for i, frame in enumerate(frames_bgr):
        canvas = _draw_overlay_hud(
            frame,
            mode_detected,
            viewpoint_detected,
            best_guess,
            i,
            tap_lookup,
            float(shake_energy[i]) / se_scale if i < len(shake_energy) else 0.0,
        )

        if phone_trace is not None and i < len(phone_trace.corners_per_frame):
            poly = phone_trace.corners_per_frame[i].astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [poly], True, (56, 210, 255), 2, cv2.LINE_AA)
            # Draw estimated virtual tap location inside phone lower screen when active.
            tap = tap_lookup.get(i) or tap_lookup.get(i - 1)
            if tap is not None:
                c = phone_trace.corners_per_frame[i]
                tl, tr, br, bl = c[0], c[1], c[2], c[3]
                # Map norm_x in [0,1] across width, norm_y in bottom 45% keyboard band.
                u = tap.norm_x
                v = 0.52 + 0.44 * tap.norm_y
                pt = (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), 10, (40, 255, 160), -1)

        if hand_trace is not None:
            rx1, ry1, rx2, ry2 = hand_trace.roi
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (90, 170, 255), 1)
            if i < len(hand_trace.landmarks_per_frame):
                for lx, ly in hand_trace.landmarks_per_frame[i]:
                    cv2.circle(canvas, (int(lx), int(ly)), 3, (50, 240, 180), -1)

        if pencil_trace is not None and i < len(pencil_trace.points):
            pt_top = pencil_trace.shaft_top[i]
            pt_grip = pencil_trace.shaft_grip[i]
            pt_tip = pencil_trace.points[i]
            cv2.line(
                canvas,
                (int(pt_top[0]), int(pt_top[1])),
                (int(pt_grip[0]), int(pt_grip[1])),
                (255, 190, 40),
                2,
                cv2.LINE_AA,
            )
            cv2.circle(canvas, (int(pt_top[0]), int(pt_top[1])), 4, (255, 110, 80), -1)
            cv2.circle(canvas, (int(pt_grip[0]), int(pt_grip[1])), 4, (80, 220, 255), -1)
            tip_px = (int(pt_tip.x), int(pt_tip.y))
            cv2.circle(canvas, tip_px, 5, (60, 255, 120) if pt_tip.pen_down else (150, 150, 160), -1)
            if pt_tip.pen_down:
                trail.append(tip_px)
            if len(trail) >= 2:
                arr = np.array(trail, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [arr], False, (80, 255, 160), 2, cv2.LINE_AA)

        annotated.append(canvas)
    return annotated


def analyze_video(
    video_path: str,
    mode: Mode = "auto",
    viewpoint: Viewpoint = "auto",
    roi: tuple[int, int, int, int] | None = None,
    output_video_path: str | None = None,
    top_k: int = 5,
    max_frames: int = 1800,
    max_side: int = 640,
    selfie_mirror: bool = False,
    use_ctc: bool = True,
    use_trocr: bool = False,
    progress_callback: Callable[[str, int], None] | None = None,
) -> AnalysisResult:
    """Run full silent motion-only analysis and text decoding on a video file."""
    def _progress(stage: str, pct: int) -> None:
        if progress_callback is not None:
            progress_callback(stage, pct)

    _progress("Loading video frames...", 10)
    vdata = load_video_frames(video_path, max_frames=max_frames, max_side=max_side)
    _progress("Stabilizing camera shake...", 25)
    stab_bgr, stab_gray, cam_motion = stabilize_frames(
        vdata.frames_bgr, vdata.frames_gray, fps=vdata.fps
    )
    n = len(stab_gray)
    _progress("Extracting micro-shake impulses...", 45)
    shake_energy, med_vx, med_vy = extract_shake_signal(stab_gray, fps=vdata.fps, roi=roi)

    detected_mode = (
        _auto_detect_mode(stab_gray, shake_energy, med_vx, med_vy)
        if mode == "auto"
        else mode
    )
    _progress(f"Tracking {detected_mode} kinematics...", 60)

    phone_trace: PhoneTrace | None = None
    hand_trace: HandTrace | None = None
    pencil_trace: PencilTrace | None = None
    taps: list[TapObservation] = []
    pencil_points: list[StrokePoint] = []
    predictions: list[PredictionCandidate] = []
    virtual_ink_b64: str | None = None
    viewpoint_detected = viewpoint if viewpoint != "auto" else "opposite"
    ctc_used = False

    if detected_mode == "phone":
        vp_phone: Viewpoint = "opposite" if viewpoint == "auto" else viewpoint
        viewpoint_detected = vp_phone
        phone_roi = roi or detect_phone_roi(stab_gray)
        shake_energy, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps, roi=phone_roi)
        phone_trace = extract_phone_taps(
            stab_gray,
            fps=vdata.fps,
            shake_energy=shake_energy,
            roi=phone_roi,
            viewpoint=vp_phone,
        )
        taps = phone_trace.taps
        predictions = decode_tap_observations(taps, top_k=top_k, include_space=True)

    elif detected_mode == "keyboard":
        hand_trace = extract_keyboard_taps(
            stab_bgr,
            stab_gray,
            fps=vdata.fps,
            shake_energy=shake_energy,
            roi=roi,
            viewpoint=viewpoint,
        )
        taps = hand_trace.taps
        viewpoint_detected = hand_trace.viewpoint_detected
        shake_energy, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps, roi=hand_trace.roi)
        predictions = decode_tap_observations(taps, top_k=top_k, include_space=True)

    elif detected_mode == "pencil":
        pencil_trace = extract_pencil_trajectory(
            stab_gray,
            fps=vdata.fps,
            viewpoint=viewpoint,
            frames_bgr=stab_bgr,
            selfie_mirror=selfie_mirror,
        )
        pencil_points = pencil_trace.rectified_points
        viewpoint_detected = "opposite" if pencil_trace.mirrored else "direct"
        ink_preds, used_flip_y = decode_pencil_strokes(
            pencil_points, viewpoint=viewpoint, top_k=top_k, use_trocr=use_trocr
        )
        virtual_ink_b64 = render_virtual_ink_png(pencil_points, flip_y=used_flip_y)

        if use_ctc and DEFAULT_CTC_MODEL_PATH.exists():
            feats_direct = extract_stroke_features(pencil_points, shake_energy=shake_energy)
            ctc_preds = predict_with_ctc(feats_direct, top_k=top_k)
            if viewpoint == "auto" and (not ctc_preds or ctc_preds[0].confidence < 0.5):
                pts_flip = [
                    StrokePoint(pt.frame_idx, pt.timestamp_s, pt.x, -pt.y, pt.pen_down, pt.confidence)
                    for pt in pencil_points
                ]
                ctc_flip = predict_with_ctc(
                    extract_stroke_features(pts_flip, shake_energy=shake_energy), top_k=top_k
                )
                if ctc_flip and (not ctc_preds or ctc_flip[0].score > ctc_preds[0].score + 2.5):
                    ctc_preds = ctc_flip
            if ctc_preds:
                ctc_used = True
                # Merge CTC neural candidates and virtual-ink candidates by weighted confidence.
                merged: dict[str, PredictionCandidate] = {}
                for cand in ctc_preds:
                    merged[cand.text] = PredictionCandidate(
                        text=cand.text,
                        score=cand.score,
                        confidence=0.55 * cand.confidence,
                        raw_sequence=cand.raw_sequence,
                        details={**cand.details, "ctc_conf": cand.confidence},
                    )
                for cand in ink_preds:
                    if cand.text in merged:
                        merged[cand.text].confidence += 0.45 * cand.confidence
                        merged[cand.text].details["ink_conf"] = cand.confidence
                    else:
                        merged[cand.text] = PredictionCandidate(
                            text=cand.text,
                            score=cand.score,
                            confidence=0.45 * cand.confidence,
                            raw_sequence=cand.raw_sequence,
                            details={**cand.details, "ink_conf": cand.confidence},
                        )
                ranked_m = sorted(merged.values(), key=lambda c: c.confidence, reverse=True)[:top_k]
                tot_c = sum(c.confidence for c in ranked_m) or 1.0
                for c in ranked_m:
                    c.confidence = round(c.confidence / tot_c, 4)
                predictions = ranked_m
            else:
                predictions = ink_preds
        else:
            predictions = ink_preds

    # Assemble unified per-frame signals for telemetry and visualization.
    signals: list[FrameSignal] = []
    for i in range(n):
        signals.append(
            FrameSignal(
                frame_idx=i,
                timestamp_s=round(float(i) / vdata.fps, 4),
                shake_energy=float(shake_energy[i]) if i < len(shake_energy) else 0.0,
                phone_pitch_vel=float(phone_trace.pitch_vel[i]) if phone_trace is not None else 0.0,
                phone_roll_vel=float(phone_trace.roll_vel[i]) if phone_trace is not None else 0.0,
                phone_recoil_z=float(phone_trace.recoil_z[i]) if phone_trace is not None else 0.0,
                finger_vel_y=float(hand_trace.finger_vel_y[i]) if hand_trace is not None else 0.0,
                finger_speed=float(hand_trace.finger_speed[i]) if hand_trace is not None else 0.0,
                pencil_speed=float(pencil_trace.speed_signal[i]) if pencil_trace is not None else 0.0,
                pencil_pen_down=bool(pencil_trace.points[i].pen_down) if pencil_trace is not None else False,
                camera_motion_px=float(cam_motion[i]) if i < len(cam_motion) else 0.0,
            )
        )

    annotated_path: str | None = None
    if output_video_path:
        _progress("Rendering annotated overlay video...", 85)
        ann_frames = _annotate_frames(
            stab_bgr,
            mode_detected=detected_mode,
            viewpoint_detected=viewpoint_detected,
            predictions=predictions,
            taps=taps,
            shake_energy=shake_energy,
            phone_trace=phone_trace,
            hand_trace=hand_trace,
            pencil_trace=pencil_trace,
        )
        annotated_path = _encode_browser_mp4(ann_frames, vdata.fps, Path(output_video_path))
    _progress("Complete", 100)

    diagnostics = {
        "video_width": vdata.width,
        "video_height": vdata.height,
        "tap_count": len(taps),
        "mean_camera_shake_px": round(float(np.mean(cam_motion)), 3),
        "peak_shake_energy": round(float(np.max(shake_energy)) if len(shake_energy) else 0.0, 4),
        "qwerty_key_count": len(QWERTY_KEYS),
        "ctc_model_used": ctc_used,
        "trocr_used": bool(use_trocr or is_trocr_cached()),
    }
    if pencil_trace is not None:
        diagnostics["baseline_angle_deg"] = round(float(np.degrees(pencil_trace.baseline_angle_rad)), 2)

    return AnalysisResult(
        mode_requested=mode,
        mode_detected=detected_mode,
        viewpoint_requested=viewpoint,
        viewpoint_detected=viewpoint_detected,
        fps=round(vdata.fps, 3),
        frame_count=n,
        duration_s=round(n / vdata.fps, 3),
        predictions=predictions,
        tap_events=taps,
        signals=signals,
        pencil_points=pencil_points,
        annotated_video_path=annotated_path,
        virtual_ink_image_b64=virtual_ink_b64,
        diagnostics=diagnostics,
    )
