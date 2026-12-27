"""Optional pretrained / fine-tuned HuggingFace TrOCR handwriting OCR integration."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

_SMALL_TROCR_MODEL_ID = "microsoft/trocr-small-handwritten"
_BASE_TROCR_MODEL_ID = "microsoft/trocr-base-handwritten"
DEFAULT_TROCR_FINETUNED_DIR = Path(__file__).resolve().parents[2] / "models" / "trocr_camera_ink"
_ALPHA_RE = re.compile(r"[^a-z ]+")


def _candidate_model_sources() -> list[str]:
    sources: list[str] = []
    if (DEFAULT_TROCR_FINETUNED_DIR / "config.json").exists():
        sources.append(str(DEFAULT_TROCR_FINETUNED_DIR))
    sources.extend([_SMALL_TROCR_MODEL_ID, _BASE_TROCR_MODEL_ID])
    return sources


def get_active_trocr_model_id() -> str | None:
    """Return identifier/path of the active cached TrOCR model, if available."""
    bundle = _load_trocr(local_files_only=True)
    if bundle is None:
        return None
    return bundle[2]


@lru_cache(maxsize=2)
def _load_trocr(local_files_only: bool = True):
    """Attempt to load TrOCR processor and model; returns (processor, model, source_id) or None."""
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except Exception:
        return None

    for source in _candidate_model_sources():
        try:
            processor = TrOCRProcessor.from_pretrained(source, local_files_only=local_files_only)
            model = VisionEncoderDecoderModel.from_pretrained(source, local_files_only=local_files_only)
            model.eval()
            return processor, model, source
        except Exception:
            continue
    return None


def reload_trocr() -> None:
    """Clear cached TrOCR weights so newly fine-tuned checkpoints load cleanly."""
    _load_trocr.cache_clear()


def is_trocr_cached() -> bool:
    """Return True if a fine-tuned checkpoint or TrOCR model is cached locally."""
    return _load_trocr(local_files_only=True) is not None


def download_trocr_model() -> bool:
    """Explicitly download and cache lightweight `microsoft/trocr-small-handwritten` weights."""
    _load_trocr.cache_clear()
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        TrOCRProcessor.from_pretrained(_SMALL_TROCR_MODEL_ID, local_files_only=False)
        VisionEncoderDecoderModel.from_pretrained(_SMALL_TROCR_MODEL_ID, local_files_only=False)
    except Exception:
        return False
    return _load_trocr(local_files_only=True) is not None


def _to_rgb_paper_pil(ink_white_on_black: np.ndarray) -> Image.Image:
    paper = 255 - ink_white_on_black
    return Image.fromarray(paper).convert("RGB")


def recognize_ink_batch_with_trocr(
    ink_images: list[np.ndarray],
    allow_download: bool = False,
    num_return_sequences: int = 3,
    max_new_tokens: int = 28,
) -> list[list[str]]:
    """Decode a batch of white-on-black virtual-ink bitmaps with TrOCR beam search."""
    if not ink_images:
        return []

    bundle = _load_trocr(local_files_only=not allow_download)
    if bundle is None and allow_download:
        _load_trocr.cache_clear()
        bundle = _load_trocr(local_files_only=False)
    if bundle is None:
        return [[] for _ in ink_images]

    processor, model, _ = bundle
    pil_imgs = [_to_rgb_paper_pil(img) for img in ink_images]

    import torch

    pixel_values = processor(images=pil_imgs, return_tensors="pt").pixel_values
    beams = max(4, num_return_sequences)
    with torch.no_grad():
        generated = model.generate(
            pixel_values,
            max_new_tokens=max_new_tokens,
            num_beams=beams,
            num_return_sequences=num_return_sequences,
        )
    decoded = processor.batch_decode(generated, skip_special_tokens=True)

    results: list[list[str]] = []
    for idx in range(len(ink_images)):
        chunk = decoded[idx * num_return_sequences : (idx + 1) * num_return_sequences]
        cleaned: list[str] = []
        for txt in chunk:
            c = " ".join(_ALPHA_RE.sub("", txt.lower()).split())
            if c and c not in cleaned:
                cleaned.append(c)
        results.append(cleaned)
    return results


def recognize_ink_with_trocr(
    ink_white_on_black: np.ndarray,
    allow_download: bool = False,
    num_return_sequences: int = 3,
) -> list[str]:
    """Run pretrained TrOCR beam decoding on a binary white-on-black virtual-ink bitmap."""
    batch = recognize_ink_batch_with_trocr(
        [ink_white_on_black],
        allow_download=allow_download,
        num_return_sequences=num_return_sequences,
    )
    return batch[0] if batch else []
