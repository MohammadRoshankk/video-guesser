"""Handwriting virtual-ink rendering, Chamfer recognition, and optional TrOCR decoding."""

from .recognizer import decode_pencil_strokes, render_virtual_ink_png
from .trocr_ocr import download_trocr_model, is_trocr_cached, recognize_ink_with_trocr

__all__ = [
    "decode_pencil_strokes",
    "download_trocr_model",
    "is_trocr_cached",
    "recognize_ink_with_trocr",
    "render_virtual_ink_png",
]
