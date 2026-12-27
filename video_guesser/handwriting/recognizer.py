"""Virtual ink renderer, character segmenter, and Chamfer+LM handwriting recognizer."""

from __future__ import annotations

import base64
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from ..keyboard_layout import LETTERS
from ..language_decoder import _phrase_coherence_bonus, decode_key_probabilities, get_lexicon_trie
from ..types import PredictionCandidate, StrokePoint, Viewpoint
from .trocr_ocr import is_trocr_cached, recognize_ink_batch_with_trocr

_CANVAS_SIZE = 32

# Canonical single/multi-stroke polyline templates in [0..1] x [0..1] box for a-z.
# Ensures reliable matching of pencil-extracted trajectories even without system fonts.
_POLYLINE_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "a": [[(0.75, 0.35), (0.35, 0.32), (0.20, 0.55), (0.25, 0.85), (0.65, 0.88), (0.78, 0.55), (0.78, 0.35), (0.82, 0.90)]],
    "b": [[(0.25, 0.08), (0.25, 0.90)], [(0.25, 0.45), (0.65, 0.38), (0.80, 0.62), (0.68, 0.88), (0.25, 0.88)]],
    "c": [[(0.78, 0.38), (0.42, 0.32), (0.20, 0.58), (0.35, 0.88), (0.78, 0.84)]],
    "d": [[(0.75, 0.08), (0.75, 0.90)], [(0.75, 0.45), (0.35, 0.38), (0.20, 0.62), (0.35, 0.88), (0.75, 0.86)]],
    "e": [[(0.22, 0.58), (0.78, 0.56), (0.72, 0.34), (0.35, 0.32), (0.18, 0.60), (0.35, 0.88), (0.78, 0.86)]],
    "f": [[(0.72, 0.14), (0.48, 0.08), (0.38, 0.30), (0.38, 0.90)], [(0.20, 0.42), (0.65, 0.42)]],
    "g": [[(0.75, 0.38), (0.35, 0.34), (0.20, 0.58), (0.38, 0.78), (0.75, 0.72), (0.75, 0.36), (0.75, 0.92), (0.50, 0.98), (0.25, 0.92)]],
    "h": [[(0.25, 0.08), (0.25, 0.90)], [(0.25, 0.52), (0.55, 0.36), (0.76, 0.50), (0.76, 0.90)]],
    "i": [[(0.50, 0.36), (0.50, 0.88)], [(0.48, 0.16), (0.52, 0.18)]],
    "j": [[(0.60, 0.36), (0.60, 0.86), (0.42, 0.96), (0.24, 0.88)], [(0.58, 0.16), (0.62, 0.18)]],
    "k": [[(0.25, 0.08), (0.25, 0.90)], [(0.75, 0.36), (0.28, 0.62), (0.78, 0.90)]],
    "l": [[(0.48, 0.08), (0.50, 0.88), (0.64, 0.90)]],
    "m": [[(0.15, 0.90), (0.15, 0.38), (0.35, 0.36), (0.50, 0.55), (0.50, 0.90)], [(0.50, 0.52), (0.68, 0.36), (0.85, 0.50), (0.85, 0.90)]],
    "n": [[(0.24, 0.90), (0.24, 0.36), (0.52, 0.34), (0.76, 0.48), (0.76, 0.90)]],
    "o": [[(0.50, 0.32), (0.22, 0.48), (0.22, 0.76), (0.50, 0.90), (0.78, 0.76), (0.78, 0.48), (0.50, 0.32)]],
    "p": [[(0.25, 0.36), (0.25, 0.98)], [(0.25, 0.40), (0.65, 0.34), (0.80, 0.56), (0.65, 0.78), (0.25, 0.76)]],
    "q": [[(0.75, 0.38), (0.35, 0.34), (0.20, 0.56), (0.36, 0.78), (0.75, 0.74), (0.75, 0.36), (0.75, 0.98)]],
    "r": [[(0.28, 0.90), (0.28, 0.36)], [(0.28, 0.54), (0.52, 0.36), (0.76, 0.40)]],
    "s": [[(0.74, 0.38), (0.45, 0.32), (0.24, 0.45), (0.50, 0.60), (0.76, 0.74), (0.50, 0.90), (0.22, 0.84)]],
    "t": [[(0.45, 0.14), (0.45, 0.84), (0.68, 0.88)], [(0.24, 0.38), (0.72, 0.38)]],
    "u": [[(0.24, 0.36), (0.24, 0.78), (0.48, 0.90), (0.76, 0.74), (0.76, 0.36), (0.76, 0.90)]],
    "v": [[(0.20, 0.36), (0.50, 0.90), (0.80, 0.36)]],
    "w": [[(0.14, 0.36), (0.32, 0.90), (0.50, 0.52), (0.68, 0.90), (0.86, 0.36)]],
    "x": [[(0.22, 0.36), (0.78, 0.90)], [(0.78, 0.36), (0.22, 0.90)]],
    "y": [[(0.22, 0.36), (0.50, 0.82)], [(0.78, 0.36), (0.46, 0.96), (0.26, 0.98)]],
    "z": [[(0.22, 0.38), (0.78, 0.38), (0.22, 0.88), (0.78, 0.88)]],
}


def _normalize_glyph_bitmap(img: np.ndarray, size: int = _CANVAS_SIZE) -> tuple[np.ndarray, float]:
    """Crop tightly around ink pixels and center inside a `size x size` binary mask."""
    ys, xs = np.where(img > 0)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8), 1.0

    x1, x2 = int(np.min(xs)), int(np.max(xs)) + 1
    y1, y2 = int(np.min(ys)), int(np.max(ys)) + 1
    crop = img[y1:y2, x1:x2]
    cw, ch = x2 - x1, y2 - y1
    aspect = cw / max(1.0, float(ch))

    target = size - 6
    scale = min(target / max(1.0, float(cw)), target / max(1.0, float(ch)))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(resized, 60, 255, cv2.THRESH_BINARY)

    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = binary
    return canvas, aspect


def _draw_polyline_glyph(ch: str, shear: float = 0.0) -> np.ndarray:
    canvas = np.zeros((64, 64), dtype=np.uint8)
    for stroke in _POLYLINE_GLYPHS[ch]:
        pts = []
        for nx, ny in stroke:
            sx = nx + shear * (0.5 - ny)
            pts.append([int(round(sx * 48 + 8)), int(round(ny * 48 + 8))])
        arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [arr], False, 255, thickness=3, lineType=cv2.LINE_AA)
    return canvas


def _discover_font_paths() -> list[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
        "/System/Library/Fonts/Supplemental/Chalkboard.ttc",
        "/System/Library/Fonts/Noteworthy.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    return [p for p in candidates if Path(p).exists()]


@lru_cache(maxsize=1)
def _get_prototype_bank() -> dict[str, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Build cached (binary_mask, distance_transform, aspect_ratio) prototypes for a-z."""
    bank: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {ch: [] for ch in LETTERS}

    # 1. Polyline prototypes across slight handwriting slant angles.
    for ch in LETTERS:
        for shear in (-0.12, 0.0, 0.14):
            bmp = _draw_polyline_glyph(ch, shear=shear)
            norm, asp = _normalize_glyph_bitmap(bmp)
            dt = cv2.distanceTransform(255 - norm, cv2.DIST_L2, 3)
            bank[ch].append((norm, dt, asp))

    # 2. System handwriting/sans fonts for additional shape diversity.
    for fp in _discover_font_paths()[:3]:
        try:
            font = ImageFont.truetype(fp, 42)
        except OSError:
            continue
        for ch in LETTERS:
            pil_img = Image.new("L", (64, 64), 0)
            draw = ImageDraw.Draw(pil_img)
            draw.text((14, 6), ch, fill=255, font=font)
            arr = np.array(pil_img, dtype=np.uint8)
            norm, asp = _normalize_glyph_bitmap(arr)
            if np.any(norm > 0):
                dt = cv2.distanceTransform(255 - norm, cv2.DIST_L2, 3)
                bank[ch].append((norm, dt, asp))

    return bank


def unroll_stacked_words(points: list[StrokePoint]) -> list[StrokePoint]:
    """Lay out overlapping/re-anchored stroke bursts left-to-right when writing stacks in place."""
    if len(points) < 12:
        return points

    active_pts = [p for p in points if p.pen_down]
    if len(active_pts) < 10:
        return points

    xs_all = np.array([p.x for p in active_pts], dtype=np.float64)
    ys_all = np.array([p.y for p in active_pts], dtype=np.float64)
    x_span = max(float(np.max(xs_all) - np.min(xs_all)), 1e-3)
    y_span = max(float(np.max(ys_all) - np.min(ys_all)), 1e-3)
    total_arc = float(
        sum(
            math.hypot(active_pts[i].x - active_pts[i - 1].x, active_pts[i].y - active_pts[i - 1].y)
            for i in range(1, len(active_pts))
        )
    )

    # Group stroke runs, splitting on >= 0.22s pen lifts (frame-rate independent) or hand resets.
    bursts: list[list[StrokePoint]] = []
    cur: list[StrokePoint] = []
    idle_run = 0
    last_active_ts: float | None = None
    last_active_x: float | None = None
    for p in points:
        if p.pen_down:
            pause_s = (p.timestamp_s - last_active_ts) if last_active_ts is not None else 0.0
            backward_jump = (
                idle_run >= 1
                and last_active_x is not None
                and (p.x - last_active_x) < -max(x_span * 0.25, y_span * 0.55)
            )
            if cur and (pause_s >= 0.22 or backward_jump):
                if sum(1 for pt in cur if pt.pen_down) >= 5:
                    bursts.append(cur)
                cur = []
            cur.append(p)
            idle_run = 0
            last_active_ts = p.timestamp_s
            last_active_x = p.x
        else:
            if cur:
                cur.append(p)
            idle_run += 1
    if sum(1 for pt in cur if pt.pen_down) >= 5:
        bursts.append(cur)

    if len(bursts) < 2:
        return points

    # Only unroll when bursts actually overlap horizontally or stack tightly in place.
    ranges = [
        (min(p.x for p in b if p.pen_down), max(p.x for p in b if p.pen_down))
        for b in bursts
    ]
    has_overlap = any(
        min(ranges[i][1], ranges[j][1]) - max(ranges[i][0], ranges[j][0])
        > 0.25 * min(ranges[i][1] - ranges[i][0], ranges[j][1] - ranges[j][0])
        for i in range(len(ranges))
        for j in range(i + 1, len(ranges))
    )
    if not has_overlap and (total_arc / x_span) < 12.0:
        return points

    burst_heights = [
        max(
            float(max(p.y for p in b if p.pen_down) - min(p.y for p in b if p.pen_down)),
            1e-3,
        )
        for b in bursts
    ]
    med_burst_y = float(np.median(burst_heights))
    unrolled: list[StrokePoint] = []
    cursor_x = 0.0
    gap_w = max(med_burst_y * 0.9, 28.0)

    for b in bursts:
        bx = np.array([p.x for p in b], dtype=np.float64)
        by = np.array([p.y for p in b], dtype=np.float64)
        if len(by) >= 80:
            # Detrend only very slow multi-second wrist sag without distorting letter heights.
            by = by - gaussian_filter1d(by, sigma=max(45.0, len(by) * 0.45))
        b_xspan = max(float(np.max(bx) - np.min(bx)), 1e-3)
        b_yspan = max(float(np.max(by) - np.min(by)), 1e-3)
        if b_xspan < 0.28 * b_yspan and len(bx) >= 12:
            bx = (bx - bx[0]) + np.arange(len(bx), dtype=np.float64) * (0.35 * b_yspan / max(1, len(bx) // 3))

        bx_shift = bx - float(np.min(bx)) + cursor_x
        for k, pt in enumerate(b):
            unrolled.append(
                StrokePoint(
                    frame_idx=pt.frame_idx,
                    timestamp_s=pt.timestamp_s,
                    x=float(bx_shift[k]),
                    y=float(by[k]),
                    pen_down=pt.pen_down,
                    confidence=pt.confidence,
                )
            )
        last = unrolled[-1]
        unrolled.append(
            StrokePoint(
                frame_idx=last.frame_idx,
                timestamp_s=last.timestamp_s,
                x=last.x,
                y=last.y,
                pen_down=False,
                confidence=0.5,
            )
        )
        cursor_x = float(np.max(bx_shift)) + gap_w

    return unrolled


def render_virtual_ink(
    points: list[StrokePoint],
    canvas_height: int = 160,
    thickness: int = 3,
    flip_y: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Render rectified stroke points onto a white virtual-ink canvas.

    Returns (binary_ink_white_on_black, word_x_spans).
    """
    points = unroll_stacked_words(points)
    active = [p for p in points if p.pen_down]
    if len(active) < 2:
        active = points
    if len(active) < 2:
        return np.zeros((canvas_height, 320), dtype=np.uint8), []

    xs = np.array([p.x for p in active], dtype=np.float64)
    ys = np.array([-p.y if flip_y else p.y for p in active], dtype=np.float64)

    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    if len(ys) >= 40:
        # Guard against single start/end hand-lift tails shrinking the entire word height.
        q5, q95 = float(np.percentile(ys, 4)), float(np.percentile(ys, 96))
        iqr_y = max(q95 - q5, 1e-3)
        min_y = max(float(np.min(ys)), q5 - 0.35 * iqr_y)
        max_y = min(float(np.max(ys)), q95 + 0.35 * iqr_y)
    else:
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
    span_x = max(max_x - min_x, 1e-3)
    span_y = max(max_y - min_y, 1e-3)

    pad = 24
    inner_h = max(48, canvas_height - 2 * pad)
    scale = inner_h / span_y
    canvas_w = max(160, min(2400, int(math.ceil(span_x * scale)) + 2 * pad))

    def _to_px(px: float, py: float) -> tuple[int, int]:
        ry = -py if flip_y else py
        ix = int(round((px - min_x) * scale + pad))
        iy = int(round((ry - min_y) * scale + pad))
        return (
            max(1, min(canvas_w - 2, ix)),
            max(1, min(canvas_height - 2, iy)),
        )

    ink = np.zeros((canvas_height, canvas_w), dtype=np.uint8)
    for i in range(1, len(points)):
        p0, p1 = points[i - 1], points[i]
        if p0.pen_down and p1.pen_down and (p1.frame_idx - p0.frame_idx) <= 4:
            c0 = _to_px(p0.x, p0.y)
            c1 = _to_px(p1.x, p1.y)
            if math.hypot(c1[0] - c0[0], c1[1] - c0[1]) < canvas_height * 0.95:
                cv2.line(ink, c0, c1, 255, thickness=thickness, lineType=cv2.LINE_AA)

    return ink, []


def render_word_ink_crops(
    points: list[StrokePoint],
    flip_y: bool = False,
    target_height: int = 96,
    x_stretch: float = 1.35,
    thickness: int = 3,
) -> list[np.ndarray]:
    """Render each time-separated word burst as a white-on-black normalized bitmap for OCR."""
    bursts: list[list[StrokePoint]] = []
    cur: list[StrokePoint] = []
    for p in points:
        if p.pen_down:
            if cur and (p.timestamp_s - cur[-1].timestamp_s) >= 0.22:
                if len(cur) >= 5:
                    bursts.append(cur)
                cur = []
            cur.append(p)
    if len(cur) >= 5:
        bursts.append(cur)

    if not bursts:
        return []

    crops: list[np.ndarray] = []
    pad = 14
    inner_h = max(32, target_height - 2 * pad)
    for s in bursts:
        xs = np.array([p.x for p in s], dtype=np.float64) * x_stretch
        ys = np.array([-p.y if flip_y else p.y for p in s], dtype=np.float64)
        if len(ys) >= 25:
            t = np.arange(len(ys), dtype=np.float64)
            slope, _ = np.polyfit(t, ys, 1)
            ys = ys - slope * (t - np.mean(t)) * 0.75
        min_x, max_x = float(np.min(xs)), float(np.max(xs))
        min_y, max_y = float(np.min(ys)), float(np.max(ys))
        sx = max(max_x - min_x, 1e-3)
        sy = max(max_y - min_y, 1e-3)
        scale = inner_h / sy
        cw = max(48, min(640, int(math.ceil(sx * scale)) + 2 * pad))
        ink = np.zeros((target_height, cw), dtype=np.uint8)
        for k in range(1, len(s)):
            if (s[k].frame_idx - s[k - 1].frame_idx) > 4:
                continue
            step_d = math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1])
            if step_d > sy * 0.85:
                continue
            x0 = max(1, min(cw - 2, int(round((xs[k - 1] - min_x) * scale + pad))))
            y0 = max(1, min(target_height - 2, int(round((ys[k - 1] - min_y) * scale + pad))))
            x1 = max(1, min(cw - 2, int(round((xs[k] - min_x) * scale + pad))))
            y1 = max(1, min(target_height - 2, int(round((ys[k] - min_y) * scale + pad))))
            cv2.line(ink, (x0, y0), (x1, y1), 255, thickness=thickness, lineType=cv2.LINE_AA)
        if np.any(ink > 0):
            crops.append(ink)
    return crops


def render_virtual_ink_png(points: list[StrokePoint], flip_y: bool = False) -> str:
    """Render human-friendly dark-ink-on-paper PNG encoded as base64."""
    ink, _ = render_virtual_ink(points, canvas_height=180, thickness=3, flip_y=flip_y)
    paper = 255 - ink
    rgb = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)
    ok, buf = cv2.imencode(".png", rgb)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _segment_characters(ink: np.ndarray) -> list[tuple[int, int, bool]]:
    """Segment virtual ink bitmap into [(x1, x2, is_word_gap_before), ...] intervals."""
    col_sum = np.sum(ink > 40, axis=0)
    ys_all = np.where(np.sum(ink > 40, axis=1) > 0)[0]
    if len(ys_all) == 0:
        return []
    line_h = max(20, int(ys_all[-1] - ys_all[0]))

    raw_spans: list[tuple[int, int]] = []
    in_seg = False
    start = 0
    for x in range(len(col_sum)):
        if col_sum[x] > 0 and not in_seg:
            start = x
            in_seg = True
        elif col_sum[x] == 0 and in_seg:
            if x - start >= 3:
                raw_spans.append((start, x))
            in_seg = False
    if in_seg and len(col_sum) - start >= 3:
        raw_spans.append((start, len(col_sum)))

    if not raw_spans:
        return []

    # Merge tiny broken fragments (e.g. offset dot/crossbar sliver) belonging to the same glyph.
    merged: list[tuple[int, int]] = [raw_spans[0]]
    for x1, x2 in raw_spans[1:]:
        px1, px2 = merged[-1]
        is_fragment = (px2 - px1) < line_h * 0.18 or (x2 - x1) < line_h * 0.18
        if is_fragment and (x1 - px2) <= max(2, int(line_h * 0.04)) and (x2 - px1) <= line_h * 0.85:
            merged[-1] = (px1, x2)
        else:
            merged.append((x1, x2))

    # Split overly wide spans (touching letters) at vertical-projection minima.
    split_spans: list[tuple[int, int]] = []
    for x1, x2 in merged:
        w = x2 - x1
        if w > line_h * 1.15:
            n_parts = max(2, int(round(w / (line_h * 0.65))))
            step = w / n_parts
            prev_cut = x1
            for k in range(1, n_parts):
                mid = int(round(x1 + k * step))
                lo = max(prev_cut + 4, mid - int(step * 0.28))
                hi = min(x2 - 4, mid + int(step * 0.28))
                if hi > lo:
                    cut = lo + int(np.argmin(col_sum[lo:hi]))
                    split_spans.append((prev_cut, cut))
                    prev_cut = cut
            if x2 - prev_cut >= 3:
                split_spans.append((prev_cut, x2))
        else:
            split_spans.append((x1, x2))

    gaps = [split_spans[i][0] - split_spans[i - 1][1] for i in range(1, len(split_spans))]
    pos_gaps = [g for g in gaps if g > 2]
    med_gap = float(np.median(pos_gaps)) if pos_gaps else line_h * 0.15
    word_gap_thresh = max(line_h * 0.42, med_gap * 2.3)

    result: list[tuple[int, int, bool]] = []
    for idx, (x1, x2) in enumerate(split_spans):
        gap_before = (x1 - split_spans[idx - 1][1]) > word_gap_thresh if idx > 0 else False
        result.append((x1, x2, gap_before))
    return result


def _score_glyph_chamfer(crop: np.ndarray) -> dict[str, float]:
    """Compute log-probabilities over a-z using bidirectional Chamfer distance + aspect prior."""
    cand_mask, cand_asp = _normalize_glyph_bitmap(crop)
    cand_pts = cand_mask > 0
    if not np.any(cand_pts):
        return {ch: -math.log(len(LETTERS)) for ch in LETTERS}

    cand_dt = cv2.distanceTransform(255 - cand_mask, cv2.DIST_L2, 3)
    bank = _get_prototype_bank()

    raw_logs: dict[str, float] = {}
    temp = 1.15
    for ch in LETTERS:
        best_dist = 1e9
        for proto_mask, proto_dt, proto_asp in bank[ch]:
            proto_pts = proto_mask > 0
            d1 = float(np.mean(proto_dt[cand_pts]))
            d2 = float(np.mean(cand_dt[proto_pts]))
            asp_pen = 0.85 * abs(math.log(max(cand_asp, 0.12) / max(proto_asp, 0.12)))
            dist = 0.5 * (d1 + d2) + asp_pen
            if dist < best_dist:
                best_dist = dist
        raw_logs[ch] = -best_dist / temp

    max_ll = max(raw_logs.values())
    log_z = max_ll + math.log(sum(math.exp(v - max_ll) for v in raw_logs.values()))
    return {ch: v - log_z for ch, v in raw_logs.items()}


def _decode_single_orientation(
    points: list[StrokePoint],
    flip_y: bool,
    top_k: int,
    use_trocr: bool = False,
) -> tuple[list[PredictionCandidate], float]:
    ink, _ = render_virtual_ink(points, canvas_height=160, thickness=3, flip_y=flip_y)
    spans = _segment_characters(ink)
    if not spans:
        return [], -1e9

    step_log_probs: list[dict[str, float]] = []
    for x1, x2, word_gap in spans:
        if word_gap:
            sp_lp = {ch: -12.0 for ch in LETTERS}
            sp_lp[" "] = -0.05
            step_log_probs.append(sp_lp)
        crop = ink[:, x1:x2]
        lp = _score_glyph_chamfer(crop)
        lp[" "] = -10.0
        step_log_probs.append(lp)

    cands = decode_key_probabilities(
        step_log_probs,
        top_k=top_k,
        allow_implicit_spaces=True,
    )

    if use_trocr or is_trocr_cached():
        word_crops = render_word_ink_crops(points, flip_y=flip_y)
        batch_imgs = [ink] + (word_crops if 1 < len(word_crops) <= 8 else [])
        batch_out = recognize_ink_batch_with_trocr(
            batch_imgs, allow_download=use_trocr, num_return_sequences=3
        )
        trocr_texts: list[str] = list(batch_out[0]) if batch_out else []
        if len(batch_out) > 1 and all(batch_out[1:]):
            word_lists = batch_out[1:]
            base_phrase = " ".join(wl[0] for wl in word_lists)
            if base_phrase and base_phrase not in trocr_texts:
                trocr_texts.append(base_phrase)
            # Also include single-word runner-up variations for multi-word clips.
            for slot_idx, alts in enumerate(word_lists):
                for alt in alts[1:2]:
                    parts = [wl[0] for wl in word_lists]
                    parts[slot_idx] = alt
                    phr = " ".join(parts)
                    if phr not in trocr_texts:
                        trocr_texts.append(phr)

        if trocr_texts:
            trie = get_lexicon_trie()
            by_text = {c.text: c for c in cands}
            base_top = cands[0].score if cands else -10.0
            for rank, txt in enumerate(trocr_texts):
                # Reward TrOCR outputs composed of valid English lexicon words.
                words = txt.split()
                valid_cnt = 0
                for w in words:
                    node = trie
                    for ch in w:
                        node = node.get(ch) if node else None
                    if node and "$" in node:
                        valid_cnt += 1
                bonus = (1.8 if valid_cnt == len(words) and words else -1.5) - 0.35 * rank + _phrase_coherence_bonus(txt)
                sc = round(base_top + bonus, 3)
                if txt in by_text:
                    by_text[txt].score = max(by_text[txt].score, sc)
                    by_text[txt].details["trocr"] = True
                else:
                    by_text[txt] = PredictionCandidate(
                        text=txt,
                        score=sc,
                        confidence=0.5,
                        raw_sequence=cands[0].raw_sequence if cands else txt,
                        details={"source": "trocr", "word_count": len(words)},
                    )
            ranked = sorted(by_text.values(), key=lambda c: c.score, reverse=True)[:top_k]
            max_s = ranked[0].score
            exps = [math.exp(max(c.score - max_s, -30.0)) for c in ranked]
            tot = sum(exps) or 1.0
            for c, e in zip(ranked, exps):
                c.confidence = round(e / tot, 4)
            cands = ranked

    best_score = cands[0].score if cands else -1e9
    return cands, best_score


def decode_pencil_strokes(
    points: list[StrokePoint],
    viewpoint: Viewpoint = "auto",
    top_k: int = 5,
    use_trocr: bool = False,
) -> tuple[list[PredictionCandidate], bool]:
    """Decode rectified pencil trajectories into ranked word/sentence predictions.

    Returns (candidates, used_flip_y).
    """
    if not points:
        return [], False

    # Evaluate upright orientation; in auto/opposite mode also check vertical reflection
    # (distinguishes tabletop opposite perspective vs vertical-plane opposite perspective).
    cands_normal, score_normal = _decode_single_orientation(
        points, flip_y=False, top_k=top_k, use_trocr=use_trocr
    )
    if viewpoint == "direct":
        return cands_normal, False

    cands_flipped, score_flipped = _decode_single_orientation(
        points, flip_y=True, top_k=top_k, use_trocr=use_trocr
    )
    if score_flipped > score_normal + 1.0:
        return cands_flipped, True
    return cands_normal, False
