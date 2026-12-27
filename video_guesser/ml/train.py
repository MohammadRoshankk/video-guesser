"""Paired video dataset management, synthetic augmentation, and PyTorch CTC training."""

from __future__ import annotations

import json
import math
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from wordfreq import top_n_list

from ..handwriting.recognizer import _POLYLINE_GLYPHS
from ..language_decoder import _COMMON_BIGRAMS
from ..types import Mode, StrokePoint, Viewpoint
from ..vision.hand_tracker import extract_keyboard_taps
from ..vision.pencil_tracker import extract_pencil_trajectory
from ..vision.phone_tracker import detect_phone_roi, extract_phone_taps
from ..vision.shake import extract_shake_signal
from ..vision.stabilizer import load_video_frames, stabilize_frames
from .ctc_model import CHAR_TO_IDX, CTC_VOCAB, DEFAULT_CTC_MODEL_PATH, TrajectoryCTCNet
from .features import FEATURE_DIM, extract_multimodal_features, extract_stroke_features

_CLEAN_RE = re.compile(r"[^a-z ]+")


def _clean_text(text: str) -> str:
    return " ".join(_CLEAN_RE.sub("", text.lower()).split())


def encode_target_text(text: str) -> list[int]:
    clean = _clean_text(text)
    return [CHAR_TO_IDX[ch] for ch in clean if ch in CHAR_TO_IDX]


def _synth_phrase_strokes(
    text: str,
    rng: np.random.Generator,
    fps: float = 30.0,
) -> list[StrokePoint]:
    """Synthesize realistic foreshortened, slanted, jittered pen trajectories for `text`."""
    shear = float(rng.uniform(-0.18, 0.22))
    y_squash = float(rng.uniform(0.28, 1.0))  # Simulates 16-deg to 90-deg camera elevation!
    char_w = float(rng.uniform(22.0, 36.0))
    char_h = float(rng.uniform(34.0, 52.0)) * y_squash
    base_tilt = float(rng.uniform(-0.15, 0.15))
    ca, sa = math.cos(base_tilt), math.sin(base_tilt)

    pts: list[StrokePoint] = []
    f_idx = 0
    cursor_x = 0.0
    last_x, last_y = 0.0, char_h * 0.5

    def _emit(px: float, py: float, down: bool) -> None:
        nonlocal f_idx
        jx = px + float(rng.normal(0.0, 0.45))
        jy = py + float(rng.normal(0.0, 0.45))
        rx = jx * ca - jy * sa
        ry = jx * sa + jy * ca
        pts.append(
            StrokePoint(
                frame_idx=f_idx,
                timestamp_s=round(f_idx / fps, 4),
                x=rx,
                y=ry,
                pen_down=down,
            )
        )
        f_idx += 1

    for ch in text:
        if ch == " ":
            next_x = cursor_x + char_w * float(rng.uniform(0.75, 1.15))
            n_gap = int(rng.integers(3, 6))
            for s in range(1, n_gap + 1):
                a = s / float(n_gap + 1)
                _emit(last_x + a * (next_x - last_x), last_y + a * (char_h * 0.5 - last_y), False)
            cursor_x = next_x
            last_x, last_y = next_x, char_h * 0.5
            continue

        strokes = _POLYLINE_GLYPHS.get(ch)
        if not strokes:
            continue
        for stroke in strokes:
            sx0 = cursor_x + (stroke[0][0] + shear * (0.5 - stroke[0][1])) * char_w
            sy0 = stroke[0][1] * char_h
            if pts:
                n_lift = int(rng.integers(2, 4))
                for s in range(1, n_lift + 1):
                    a = s / float(n_lift + 1)
                    _emit(last_x + a * (sx0 - last_x), last_y + a * (sy0 - last_y), False)
            _emit(sx0, sy0, True)
            for idx in range(1, len(stroke)):
                p0, p1 = stroke[idx - 1], stroke[idx]
                x0 = cursor_x + (p0[0] + shear * (0.5 - p0[1])) * char_w
                y0 = p0[1] * char_h
                x1 = cursor_x + (p1[0] + shear * (0.5 - p1[1])) * char_w
                y1 = p1[1] * char_h
                n_sub = int(rng.integers(3, 6))
                for s in range(1, n_sub + 1):
                    a = s / float(n_sub)
                    _emit(x0 + a * (x1 - x0), y0 + a * (y1 - y0), True)
            last_x, last_y = pts[-1].x, pts[-1].y
        cursor_x += char_w * float(rng.uniform(1.05, 1.38))

    return pts


def _augment_features(feats: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic temporal speed warp & kinematic jitter to feature tensors."""
    t_len = len(feats)
    if t_len < 8:
        return feats
    warp = float(rng.uniform(0.85, 1.18))
    new_t = max(8, int(round(t_len * warp)))
    idx_old = np.arange(t_len, dtype=np.float64)
    idx_new = np.linspace(0, t_len - 1, new_t)
    out = np.zeros((new_t, feats.shape[1]), dtype=np.float32)
    for d in range(feats.shape[1]):
        out[:, d] = np.interp(idx_new, idx_old, feats[:, d]).astype(np.float32)
    noise = rng.normal(0.0, 0.04, size=out.shape).astype(np.float32)
    # Keep binary pen-down/tap channel clean.
    noise[:, 7] = 0.0
    return out + noise


def extract_video_training_features(
    video_path: str,
    mode: Mode = "auto",
    viewpoint: Viewpoint = "auto",
    selfie_mirror: bool = False,
) -> np.ndarray:
    """Extract normalized `(T, 12)` kinematic sequence directly from a labeled training video."""
    vdata = load_video_frames(video_path, max_frames=1800, max_side=640)
    stab_bgr, stab_gray, _ = stabilize_frames(vdata.frames_bgr, vdata.frames_gray, fps=vdata.fps)
    shake_energy, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps)

    chosen = mode
    if chosen == "auto":
        # Lightweight detection: prefer explicit mode in labels when available.
        chosen = "pencil"

    if chosen == "pencil":
        tr = extract_pencil_trajectory(
            stab_gray,
            fps=vdata.fps,
            viewpoint=viewpoint,
            frames_bgr=stab_bgr,
            selfie_mirror=selfie_mirror,
        )
        return extract_stroke_features(tr.rectified_points, shake_energy=shake_energy)

    n = len(stab_gray)
    from ..types import FrameSignal

    if chosen == "phone":
        roi = detect_phone_roi(stab_gray)
        se, _, _ = extract_shake_signal(stab_gray, fps=vdata.fps, roi=roi)
        pt = extract_phone_taps(stab_gray, fps=vdata.fps, shake_energy=se, roi=roi, viewpoint=viewpoint)
        sigs = [
            FrameSignal(
                frame_idx=i,
                timestamp_s=round(i / vdata.fps, 4),
                shake_energy=float(se[i]),
                phone_pitch_vel=float(pt.pitch_vel[i]),
                phone_roll_vel=float(pt.roll_vel[i]),
                phone_recoil_z=float(pt.recoil_z[i]),
            )
            for i in range(n)
        ]
        return extract_multimodal_features(sigs, taps=pt.taps)

    ht = extract_keyboard_taps(stab_bgr, stab_gray, fps=vdata.fps, shake_energy=shake_energy, viewpoint=viewpoint)
    sigs = [
        FrameSignal(
            frame_idx=i,
            timestamp_s=round(i / vdata.fps, 4),
            shake_energy=float(shake_energy[i]),
            finger_vel_y=float(ht.finger_vel_y[i]),
            finger_speed=float(ht.finger_speed[i]),
        )
        for i in range(n)
    ]
    return extract_multimodal_features(sigs, taps=ht.taps)


def collect_paired_sample(
    video_path: str,
    text: str,
    data_dir: str | Path = "training_data",
    mode: Mode = "pencil",
    viewpoint: Viewpoint = "auto",
    selfie_mirror: bool = False,
) -> dict:
    """Register a labeled `(video, ground_truth_text)` pair and cache its kinematic features."""
    clean = _clean_text(text)
    if not clean:
        raise ValueError("Ground-truth text must contain alphabetic characters.")

    root = Path(data_dir)
    clips_dir = root / "clips"
    cache_dir = root / "features"
    clips_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    sample_id = uuid.uuid4().hex[:10]
    dst_clip = clips_dir / f"{sample_id}{src.suffix or '.mp4'}"
    shutil.copy2(src, dst_clip)

    feats = extract_video_training_features(
        str(dst_clip), mode=mode, viewpoint=viewpoint, selfie_mirror=selfie_mirror
    )
    feat_path = cache_dir / f"{sample_id}.npy"
    np.save(feat_path, feats)

    entry = {
        "id": sample_id,
        "video": str(dst_clip.relative_to(root)),
        "features": str(feat_path.relative_to(root)),
        "text": clean,
        "mode": mode,
        "viewpoint": viewpoint,
        "selfie_mirror": selfie_mirror,
        "frames": int(len(feats)),
    }
    manifest = root / "labels.jsonl"
    with manifest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_paired_video_dataset(data_dir: str | Path) -> list[tuple[np.ndarray, str]]:
    """Load `(features, clean_text)` pairs from `labels.jsonl` and `.txt` sidecar videos."""
    root = Path(data_dir)
    if not root.exists():
        return []

    dataset: list[tuple[np.ndarray, str]] = []
    manifest = root / "labels.jsonl"
    seen_videos: set[Path] = set()

    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = _clean_text(rec["text"])
            if not txt:
                continue
            feat_rel = rec.get("features")
            vid_rel = rec.get("video")
            if feat_rel and (root / feat_rel).exists():
                feats = np.load(root / feat_rel)
                dataset.append((feats.astype(np.float32), txt))
                if vid_rel:
                    seen_videos.add((root / vid_rel).resolve())
            elif vid_rel and (root / vid_rel).exists():
                vpath = root / vid_rel
                seen_videos.add(vpath.resolve())
                feats = extract_video_training_features(
                    str(vpath),
                    mode=rec.get("mode", "pencil"),
                    viewpoint=rec.get("viewpoint", "auto"),
                    selfie_mirror=bool(rec.get("selfie_mirror", False)),
                )
                dataset.append((feats, txt))

    # Also discover `<video>.mp4` + `<video>.txt` sidecar pairs directly inside `data_dir`.
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
        for vpath in sorted(root.glob(ext)):
            if vpath.resolve() in seen_videos:
                continue
            txt_path = vpath.with_suffix(".txt")
            if txt_path.exists():
                txt = _clean_text(txt_path.read_text(encoding="utf-8"))
                if txt:
                    feats = extract_video_training_features(str(vpath), mode="pencil")
                    dataset.append((feats, txt))

    return dataset


@dataclass
class TrainSummary:
    model_path: str
    epochs: int
    real_samples: int
    synthetic_samples: int
    final_train_loss: float
    val_loss: float


def train_ctc_model(
    data_dir: str | Path | None = None,
    out_model_path: str | Path | None = None,
    epochs: int = 18,
    synthetic_samples: int = 600,
    batch_size: int = 24,
    lr: float = 2e-3,
    resume: bool = True,
    seed: int = 42,
    progress_callback: Callable[[int, float, float], None] | None = None,
) -> TrainSummary:
    """Train or fine-tune `TrajectoryCTCNet` with paired video data + synthetic strokes."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    real_pairs = load_paired_video_dataset(data_dir) if data_dir else []

    # Build diverse synthetic phrase corpus (1-2 word English phrases).
    top_words = [w for w in top_n_list("en", 1500) if w.isalpha() and 2 <= len(w) <= 8]
    bigrams = [f"{a} {b}" for a, b in _COMMON_BIGRAMS]

    samples: list[tuple[np.ndarray, list[int]]] = []
    real_base: list[tuple[np.ndarray, list[int]]] = []
    for feats, txt in real_pairs:
        ids = encode_target_text(txt)
        if ids and len(feats) >= len(ids) * 2:
            real_base.append((feats, ids))
            # Add speed/noise augmentations per real clip to prevent overfitting small sets.
            for _ in range(10):
                aug = _augment_features(feats, rng)
                if len(aug) >= len(ids) * 2:
                    samples.append((aug, ids))

    for idx in range(synthetic_samples):
        if idx % 3 == 0 and bigrams:
            phrase = bigrams[int(rng.integers(0, len(bigrams)))]
        elif idx % 4 == 0 and len(top_words) >= 2:
            w1 = top_words[int(rng.integers(0, min(400, len(top_words))))]
            w2 = top_words[int(rng.integers(0, min(400, len(top_words))))]
            phrase = f"{w1} {w2}"
        else:
            phrase = top_words[int(rng.integers(0, len(top_words)))]
        pts = _synth_phrase_strokes(phrase, rng)
        feats = extract_stroke_features(pts)
        ids = encode_target_text(phrase)
        if ids and len(feats) >= len(ids) * 2:
            samples.append((feats, ids))

    if len(samples) + len(real_base) < 4:
        raise ValueError("Not enough valid training samples to train CTC model.")

    perm = rng.permutation(len(samples))
    n_val = max(2, min(len(samples) // 8, 80))
    val_set = [samples[i] for i in perm[:n_val]]
    # Always keep every original un-augmented real clip in the training split.
    train_set = real_base + [samples[i] for i in perm[n_val:]]

    out_path = Path(out_model_path) if out_model_path is not None else DEFAULT_CTC_MODEL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = TrajectoryCTCNet(in_dim=FEATURE_DIM, vocab_size=len(CTC_VOCAB))
    if resume and out_path.exists():
        try:
            ckpt = torch.load(str(out_path), map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state"])
        except Exception:
            pass

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)

    def _collate(batch: list[tuple[np.ndarray, list[int]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        max_t = max(len(x) for x, _ in batch)
        x_pad = torch.zeros((len(batch), max_t, FEATURE_DIM), dtype=torch.float32)
        in_lens = torch.zeros(len(batch), dtype=torch.long)
        tgt_list: list[int] = []
        tgt_lens = torch.zeros(len(batch), dtype=torch.long)
        for bi, (feat, tgt) in enumerate(batch):
            t_cur = len(feat)
            x_pad[bi, :t_cur] = torch.from_numpy(feat)
            in_lens[bi] = t_cur
            tgt_list.extend(tgt)
            tgt_lens[bi] = len(tgt)
        return x_pad, torch.tensor(tgt_list, dtype=torch.long), in_lens, tgt_lens

    final_train_loss = 0.0
    val_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_set))
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            batch_idxs = order[start : start + batch_size]
            batch = [train_set[int(i)] for i in batch_idxs]
            x_pad, targets, in_lens, tgt_lens = _collate(batch)

            optimizer.zero_grad()
            log_probs = model(x_pad)  # (B, T, V)
            loss = ctc_loss_fn(log_probs.transpose(0, 1), targets, in_lens, tgt_lens)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        final_train_loss = ep_loss / max(1, n_batches)

        model.eval()
        with torch.no_grad():
            vx, vt, vil, vtl = _collate(val_set)
            vlp = model(vx)
            val_loss = float(ctc_loss_fn(vlp.transpose(0, 1), vt, vil, vtl).item())

        if progress_callback is not None:
            progress_callback(ep, final_train_loss, val_loss)

    torch.save(
        {
            "model_state": model.state_dict(),
            "in_dim": FEATURE_DIM,
            "conv_channels": model.conv_channels,
            "hidden_size": model.hidden_size,
            "num_layers": model.num_layers,
            "vocab_size": model.vocab_size,
            "epochs": epochs,
            "real_samples": len(real_pairs),
            "val_loss": val_loss,
        },
        str(out_path),
    )

    return TrainSummary(
        model_path=str(out_path),
        epochs=epochs,
        real_samples=len(real_pairs),
        synthetic_samples=synthetic_samples,
        final_train_loss=round(final_train_loss, 4),
        val_loss=round(val_loss, 4),
    )
