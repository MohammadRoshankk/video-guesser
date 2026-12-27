"""End-to-end silent video-to-text inference tests across phone, keyboard, and pencil modes."""

from __future__ import annotations

import asyncio
import time
from io import BytesIO

from starlette.datastructures import UploadFile

from video_guesser.pipeline import analyze_video
from video_guesser.synthetic import (
    generate_keyboard_typing_video,
    generate_pencil_writing_video,
    generate_phone_typing_video,
)
from video_guesser.web.app import DemoRequest, api_analyze, api_demo, get_job_status, health


def test_e2e_silent_phone_opposite_view(tmp_path) -> None:
    vid = generate_phone_typing_video("hello world", tmp_path / "phone.mp4", fps=60.0, opposite=True)
    out_vid = tmp_path / "phone_out.mp4"
    res = analyze_video(str(vid), mode="auto", viewpoint="opposite", output_video_path=str(out_vid))

    assert res.mode_detected == "phone"
    assert out_vid.exists() and out_vid.stat().st_size > 1000
    top3 = [p.text for p in res.predictions[:3]]
    assert "hello world" in top3


def test_e2e_silent_keyboard_opposite_view(tmp_path) -> None:
    vid = generate_keyboard_typing_video("hello world", tmp_path / "kbd.mp4", fps=60.0, opposite=True)
    res = analyze_video(str(vid), mode="keyboard", viewpoint="opposite")

    assert res.mode_detected == "keyboard"
    assert res.predictions
    top5 = [p.text for p in res.predictions[:5]]
    assert any("hello" in t or "world" in t for t in top5)


def test_e2e_silent_pencil_hidden_ink_opposite_view(tmp_path) -> None:
    vid = generate_pencil_writing_video("cat", tmp_path / "pencil.mp4", fps=30.0, opposite=True, hide_ink=True)
    res = analyze_video(str(vid), mode="pencil", viewpoint="opposite")

    assert res.mode_detected == "pencil"
    assert res.virtual_ink_image_b64 is not None and len(res.virtual_ink_image_b64) > 100
    assert res.predictions
    top5 = [p.text for p in res.predictions[:5]]
    assert "cat" in top5


def test_web_app_endpoints(tmp_path) -> None:
    assert health() == {"status": "ok"}
    resp = api_demo(DemoRequest(mode="phone", text="hello", opposite=True))
    assert resp["mode_detected"] == "phone"
    assert resp["predictions"]

    # Verify async upload + polling job lifecycle works end-to-end.
    vid = generate_phone_typing_video("hi", tmp_path / "upload_hi.mp4", fps=60.0, opposite=True)
    upload = UploadFile(filename="upload_hi.mp4", file=BytesIO(vid.read_bytes()))
    job_init = asyncio.run(api_analyze(file=upload, mode="phone", viewpoint="opposite", top_k=3))
    assert job_init["status"] == "running"
    job_id = job_init["job_id"]

    deadline = time.time() + 30.0
    job = {}
    while time.time() < deadline:
        job = get_job_status(job_id)
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.2)

    assert job.get("status") == "done", job
    assert job["result"]["annotated_video_url"] == f"/api/jobs/{job_id}/video"


def test_pencil_unroll_stacked_words_decodes_both_words() -> None:
    """Two words written in overlapping page coordinates should unroll and decode cleanly."""
    from video_guesser.handwriting.recognizer import _POLYLINE_GLYPHS, decode_pencil_strokes
    from video_guesser.types import StrokePoint

    pts: list[StrokePoint] = []
    f_idx = 0
    for word in ("cat", "dog"):
        cx = 0.0  # Intentionally reset X back to 0 for each word so words overlap!
        for ch in word:
            for stroke in _POLYLINE_GLYPHS[ch]:
                for x_n, y_n in stroke:
                    pts.append(
                        StrokePoint(
                            frame_idx=f_idx,
                            timestamp_s=round(f_idx / 30.0, 4),
                            x=cx + x_n * 30.0,
                            y=y_n * 44.0,
                            pen_down=True,
                        )
                    )
                    f_idx += 1
                # Pen-up jump between strokes (short gap < 6 frames).
                pts.append(StrokePoint(f_idx, round(f_idx / 30.0, 4), pts[-1].x, pts[-1].y, pen_down=False))
                f_idx += 1
            cx += 38.0
        # 8-frame pen-up pause + hand reset before next word.
        for _ in range(8):
            pts.append(StrokePoint(f_idx, round(f_idx / 30.0, 4), pts[-1].x, pts[-1].y, pen_down=False))
            f_idx += 1

    preds, _ = decode_pencil_strokes(pts, viewpoint="direct", top_k=5)
    assert preds
    assert any("cat" in p.text and "dog" in p.text for p in preds[:5]), preds
