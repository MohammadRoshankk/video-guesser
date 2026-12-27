"""Tests for PyTorch TrajectoryCTCNet, paired dataset collection, and CTC training."""

from __future__ import annotations

import numpy as np

from video_guesser.handwriting.recognizer import render_virtual_ink, render_word_ink_crops
from video_guesser.handwriting.trocr_ocr import get_active_trocr_model_id, is_trocr_cached
from video_guesser.ml.ctc_model import CTC_VOCAB, TrajectoryCTCNet, load_ctc_model, predict_with_ctc
from video_guesser.ml.features import FEATURE_DIM, extract_stroke_features
from video_guesser.ml.train import _synth_phrase_strokes, collect_paired_sample, train_ctc_model
from video_guesser.ml.trocr_train import _distort_camera_ink
from video_guesser.synthetic import generate_pencil_writing_video


def test_ctc_model_forward_and_feature_extraction() -> None:
    rng = np.random.default_rng(11)
    pts = _synth_phrase_strokes("hello world", rng)
    feats = extract_stroke_features(pts)
    assert feats.ndim == 2 and feats.shape[1] == FEATURE_DIM
    assert np.all(np.isfinite(feats))

    net = TrajectoryCTCNet()
    import torch

    out = net(torch.from_numpy(feats).unsqueeze(0))
    assert out.shape == (1, len(feats), len(CTC_VOCAB))


def test_collect_and_train_ctc_on_paired_video(tmp_path) -> None:
    vid = generate_pencil_writing_video("cat", tmp_path / "cat_train.mp4", fps=30.0, opposite=True)
    data_dir = tmp_path / "train_data"
    entry = collect_paired_sample(
        str(vid),
        text="cat",
        data_dir=data_dir,
        mode="pencil",
        viewpoint="opposite",
    )
    assert entry["text"] == "cat"
    assert entry["frames"] > 10

    ckpt = tmp_path / "ctc_test.pt"
    summary = train_ctc_model(
        data_dir=data_dir,
        out_model_path=ckpt,
        epochs=4,
        synthetic_samples=24,
        batch_size=8,
        resume=False,
    )
    assert summary.real_samples == 1
    assert ckpt.exists()

    loaded = load_ctc_model(ckpt)
    assert loaded is not None
    feats = np.load(data_dir / entry["features"])
    preds = predict_with_ctc(feats, model=loaded, top_k=3)
    assert isinstance(preds, list)


def test_trocr_adapter_and_word_crop_rendering() -> None:
    rng = np.random.default_rng(7)
    pts_a = _synth_phrase_strokes("hello", rng)
    pts_b = _synth_phrase_strokes("world", rng)
    t_offset = pts_a[-1].timestamp_s + 0.35
    f_offset = pts_a[-1].frame_idx + 11
    combined = list(pts_a) + [
        type(p)(p.frame_idx + f_offset, round(p.timestamp_s + t_offset, 4), p.x + 120.0, p.y, p.pen_down, p.confidence)
        for p in pts_b
    ]
    crops = render_word_ink_crops(combined)
    assert len(crops) == 2
    ink, _ = render_virtual_ink(combined, canvas_height=112, thickness=3)
    distorted = _distort_camera_ink(ink, rng)
    assert distorted.mode == "RGB"
    assert distorted.size == (ink.shape[1], ink.shape[0])
    assert is_trocr_cached() is True
    assert get_active_trocr_model_id() is not None
