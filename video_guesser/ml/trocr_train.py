"""Parameter-efficient adaptation of pretrained TrOCR-small to camera-tracked virtual ink."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from wordfreq import top_n_list

from ..handwriting.recognizer import (
    _discover_font_paths,
    render_virtual_ink,
    render_word_ink_crops,
)
from ..handwriting.trocr_ocr import (
    DEFAULT_TROCR_FINETUNED_DIR,
    _SMALL_TROCR_MODEL_ID,
    reload_trocr,
)
from ..vision.pencil_tracker import extract_pencil_trajectory
from ..vision.stabilizer import load_video_frames, stabilize_frames
from .train import _clean_text, _synth_phrase_strokes


@dataclass
class TrOCRTrainSummary:
    model_dir: str
    epochs: int
    real_samples: int
    synthetic_samples: int
    final_train_loss: float
    val_loss: float


def _render_font_word(text: str, fonts: list[ImageFont.FreeTypeFont], rng: np.random.Generator) -> np.ndarray | None:
    if not fonts:
        return None
    font = fonts[int(rng.integers(0, len(fonts)))]
    w_est = max(96, len(text) * 28 + 32)
    pil_img = Image.new("L", (w_est, 96), 0)
    draw = ImageDraw.Draw(pil_img)
    draw.text((16, 18), text, fill=255, font=font)
    arr = np.array(pil_img, dtype=np.uint8)
    xs = np.where(np.sum(arr > 0, axis=0) > 0)[0]
    if len(xs) == 0:
        return None
    x1 = max(0, int(xs[0]) - 14)
    x2 = min(arr.shape[1], int(xs[-1]) + 15)
    return arr[:, x1:x2]


def _distort_camera_ink(ink_white_on_black: np.ndarray, rng: np.random.Generator) -> Image.Image:
    """Apply realistic camera-tracking shear, foreshortening, blur, and bridge artifacts."""
    h, w = ink_white_on_black.shape[:2]
    work = ink_white_on_black.copy()

    # Shear + subtle baseline tilt mimicking off-axis desk perspective.
    shear = float(rng.uniform(-0.34, 0.34))
    y_squash = float(rng.uniform(0.55, 1.0))
    mat = np.array([[1.0, shear, -shear * h * 0.5], [0.0, y_squash, h * (1.0 - y_squash) * 0.5]], dtype=np.float32)
    work = cv2.warpAffine(work, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Occasional accidental pen-lift bridge streak across foreground points.
    if float(rng.random()) < 0.28:
        ys, xs = np.where(work > 80)
        if len(xs) >= 12:
            i0, i1 = int(rng.integers(0, len(xs))), int(rng.integers(0, len(xs)))
            cv2.line(work, (int(xs[i0]), int(ys[i0])), (int(xs[i1]), int(ys[i1])), 210, 2, cv2.LINE_AA)

    if float(rng.random()) < 0.28:
        work = cv2.dilate(work, np.ones((2, 2), dtype=np.uint8))
    if float(rng.random()) < 0.25:
        work = cv2.GaussianBlur(work, (3, 3), 0)

    paper = 255 - work
    return Image.fromarray(paper).convert("RGB")


def _extract_real_ink_pairs(data_dir: Path) -> list[tuple[np.ndarray, str]]:
    """Render clean full-line & word-level virtual-ink bitmaps from labeled real pencil videos."""
    manifest = data_dir / "labels.jsonl"
    if not manifest.exists():
        return []

    pairs: list[tuple[np.ndarray, str]] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("mode", "pencil") != "pencil":
            continue
        vid_rel = rec.get("video")
        if not vid_rel:
            continue
        vpath = data_dir / vid_rel
        if not vpath.exists():
            continue
        txt = _clean_text(rec.get("text", ""))
        if not txt:
            continue

        vdata = load_video_frames(str(vpath), max_frames=1800, max_side=640)
        stab_bgr, stab_gray, _ = stabilize_frames(vdata.frames_bgr, vdata.frames_gray, fps=vdata.fps)
        tr = extract_pencil_trajectory(
            stab_gray,
            fps=vdata.fps,
            viewpoint=rec.get("viewpoint", "auto"),
            frames_bgr=stab_bgr,
            selfie_mirror=bool(rec.get("selfie_mirror", False)),
        )
        ink_line, _ = render_virtual_ink(tr.rectified_points, canvas_height=120, thickness=3, flip_y=False)
        if np.any(ink_line > 0):
            pairs.append((ink_line, txt))

        words = txt.split()
        crops = render_word_ink_crops(tr.rectified_points, flip_y=False, target_height=96)
        if len(crops) == len(words) and len(words) > 1:
            for crop, word in zip(crops, words):
                pairs.append((crop, word))
    return pairs


def train_trocr_model(
    data_dir: str | Path | None = None,
    out_model_dir: str | Path | None = None,
    base_model_id: str = _SMALL_TROCR_MODEL_ID,
    epochs: int = 3,
    synthetic_samples: int = 160,
    batch_size: int = 8,
    lr: float = 3e-5,
    seed: int = 42,
    progress_callback: Callable[[int, float, float], None] | None = None,
) -> TrOCRTrainSummary:
    """Fine-tune lightweight TrOCR encoder + cross-attention on distorted virtual ink + real clips."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    processor = TrOCRProcessor.from_pretrained(base_model_id, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(base_model_id, local_files_only=True)
    gen_cfg = model.generation_config
    pad_id = gen_cfg.pad_token_id if gen_cfg.pad_token_id is not None else processor.tokenizer.pad_token_id
    eos_id = gen_cfg.eos_token_id if gen_cfg.eos_token_id is not None else processor.tokenizer.eos_token_id
    dec_start_id = gen_cfg.decoder_start_token_id if gen_cfg.decoder_start_token_id is not None else eos_id
    model.config.pad_token_id = pad_id
    model.config.eos_token_id = eos_id
    model.config.decoder_start_token_id = dec_start_id
    model.config.vocab_size = model.config.decoder.vocab_size

    # Freeze the entire English text decoder so language knowledge cannot mode-collapse;
    # adapt only the DeiT vision encoder to camera-tracked virtual ink geometry.
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("encoder.")

    top_words = [w for w in top_n_list("en", 3500) if w.isalpha() and 2 <= len(w) <= 10]
    loaded_fonts: list[ImageFont.FreeTypeFont] = []
    for fp in _discover_font_paths()[:3]:
        try:
            loaded_fonts.append(ImageFont.truetype(fp, 48))
        except OSError:
            continue

    synth_items: list[tuple[Image.Image, str]] = []
    for idx in range(synthetic_samples):
        if idx % 3 == 0 and len(top_words) >= 2:
            w1 = top_words[int(rng.integers(0, len(top_words)))]
            w2 = top_words[int(rng.integers(0, len(top_words)))]
            phrase = f"{w1} {w2}"
        else:
            phrase = top_words[int(rng.integers(0, len(top_words)))]

        raw_ink: np.ndarray | None = None
        if loaded_fonts and float(rng.random()) < 0.45:
            raw_ink = _render_font_word(phrase, loaded_fonts, rng)
        if raw_ink is None:
            pts = _synth_phrase_strokes(phrase, rng)
            raw_ink, _ = render_virtual_ink(
                pts, canvas_height=112, thickness=int(rng.integers(3, 6)), flip_y=False
            )
        synth_items.append((_distort_camera_ink(raw_ink, rng), phrase))

    real_raw = _extract_real_ink_pairs(Path(data_dir)) if data_dir else []
    real_items: list[tuple[Image.Image, str]] = []
    for ink_arr, txt in real_raw:
        real_items.append((Image.fromarray(255 - ink_arr).convert("RGB"), txt))
        real_items.append((_distort_camera_ink(ink_arr, rng), txt))

    perm = rng.permutation(len(synth_items))
    n_val = max(4, min(24, len(synth_items) // 8))
    val_set = [synth_items[int(i)] for i in perm[:n_val]]
    train_set = [synth_items[int(i)] for i in perm[n_val:]] + real_items

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * math.ceil(len(train_set) / max(1, batch_size)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    def _collate(batch: list[tuple[Image.Image, str]]) -> tuple[torch.Tensor, torch.Tensor]:
        imgs = [im for im, _ in batch]
        txts = [t for _, t in batch]
        pv = processor(images=imgs, return_tensors="pt").pixel_values
        seqs = [
            processor.tokenizer(t, add_special_tokens=False).input_ids + [eos_id]
            for t in txts
        ]
        max_len = max(len(s) for s in seqs)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        for bi, s in enumerate(seqs):
            labels[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
        return pv, labels

    final_train_loss = 0.0
    val_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_set))
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            batch = [train_set[int(i)] for i in order[start : start + batch_size]]
            pv, labels = _collate(batch)
            optimizer.zero_grad()
            loss = model(pixel_values=pv, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            n_batches += 1

        final_train_loss = ep_loss / max(1, n_batches)
        model.eval()
        with torch.no_grad():
            v_losses = []
            for start in range(0, len(val_set), batch_size):
                vpv, vlab = _collate(val_set[start : start + batch_size])
                v_losses.append(float(model(pixel_values=vpv, labels=vlab).loss.item()))
            val_loss = float(np.mean(v_losses)) if v_losses else 0.0

        if progress_callback is not None:
            progress_callback(ep, final_train_loss, val_loss)

    out_dir = Path(out_model_dir) if out_model_dir is not None else DEFAULT_TROCR_FINETUNED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    reload_trocr()

    return TrOCRTrainSummary(
        model_dir=str(out_dir),
        epochs=epochs,
        real_samples=len(real_raw),
        synthetic_samples=synthetic_samples,
        final_train_loss=round(final_train_loss, 4),
        val_loss=round(val_loss, 4),
    )
