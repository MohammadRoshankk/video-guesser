"""FastAPI application for silent video upload, async job polling, and model training."""

from __future__ import annotations

import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from ..handwriting.trocr_ocr import is_trocr_cached
from ..ml.ctc_model import DEFAULT_CTC_MODEL_PATH
from ..ml.train import collect_paired_sample, load_paired_video_dataset, train_ctc_model
from ..pipeline import analyze_video
from ..synthetic import (
    generate_keyboard_typing_video,
    generate_pencil_writing_video,
    generate_phone_typing_video,
)
from ..types import Mode, Viewpoint

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_JOBS_DIR = Path(tempfile.gettempdir()) / "video_guesser_jobs"
_JOBS_DIR.mkdir(parents=True, exist_ok=True)
_TRAINING_DIR = Path(__file__).resolve().parents[2] / "training_data"

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}

app = FastAPI(title="Silent Video-to-Text Guesser", version="0.2.0")


class DemoRequest(BaseModel):
    mode: Mode = "phone"
    text: str = "hello world"
    opposite: bool = True


def _update_job(job_id: str, **updates: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.setdefault(job_id, {"job_id": job_id})
        job.update(updates)


def _run_analyze_job(
    job_id: str,
    input_path: Path,
    output_video_path: Path,
    mode: Mode,
    viewpoint: Viewpoint,
    top_k: int,
    selfie_mirror: bool,
    use_trocr: bool,
) -> None:
    try:
        def _on_progress(stage: str, pct: int) -> None:
            _update_job(job_id, status="running", stage=stage, progress=pct)

        result = analyze_video(
            video_path=str(input_path),
            mode=mode,
            viewpoint=viewpoint,
            output_video_path=str(output_video_path),
            top_k=max(1, min(10, top_k)),
            selfie_mirror=selfie_mirror,
            use_trocr=use_trocr,
            progress_callback=_on_progress,
        )
        payload = result.to_dict()
        payload["job_id"] = job_id
        payload["annotated_video_url"] = f"/api/jobs/{job_id}/video"
        _update_job(job_id, status="done", stage="Complete", progress=100, result=payload)
    except Exception as exc:
        _update_job(job_id, status="error", stage="Failed", error=str(exc))


def _run_train_job(job_id: str, epochs: int = 10, synthetic_samples: int = 200) -> None:
    try:
        def _on_epoch(ep: int, tr_loss: float, val_loss: float) -> None:
            pct = int(10 + 85 * (ep / max(1, epochs)))
            _update_job(
                job_id,
                status="running",
                stage=f"Training CTC epoch {ep}/{epochs} (val_loss={val_loss:.3f})...",
                progress=pct,
            )

        summary = train_ctc_model(
            data_dir=_TRAINING_DIR,
            epochs=epochs,
            synthetic_samples=synthetic_samples,
            resume=True,
            progress_callback=_on_epoch,
        )
        _update_job(
            job_id,
            status="done",
            stage="Training complete",
            progress=100,
            result={
                "model_path": summary.model_path,
                "epochs": summary.epochs,
                "real_samples": summary.real_samples,
                "synthetic_samples": summary.synthetic_samples,
                "final_train_loss": summary.final_train_loss,
                "val_loss": summary.val_loss,
            },
        )
    except Exception as exc:
        _update_job(job_id, status="error", stage="Training failed", error=str(exc))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/ml/status")
def ml_status() -> dict[str, Any]:
    real_count = len(load_paired_video_dataset(_TRAINING_DIR)) if _TRAINING_DIR.exists() else 0
    return {
        "ctc_model_exists": DEFAULT_CTC_MODEL_PATH.exists(),
        "trocr_cached": is_trocr_cached(),
        "paired_samples": real_count,
    }


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    mode: Mode = Form("auto"),
    viewpoint: Viewpoint = Form("auto"),
    top_k: int = Form(5),
    selfie_mirror: bool = Form(False),
    use_trocr: bool = Form(False),
) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = _JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    input_path = job_dir / f"input{suffix}"
    output_video_path = job_dir / "annotated.mp4"

    with input_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    _update_job(
        job_id,
        status="running",
        stage="Queued for analysis...",
        progress=5,
        result=None,
        error=None,
    )
    _EXECUTOR.submit(
        _run_analyze_job,
        job_id,
        input_path,
        output_video_path,
        mode,
        viewpoint,
        top_k,
        selfie_mirror,
        use_trocr,
    )
    return {"job_id": job_id, "status": "running", "stage": "Queued for analysis...", "progress": 5}


@app.post("/api/collect")
async def api_collect(
    file: UploadFile = File(...),
    text: str = Form(...),
    mode: Mode = Form("pencil"),
    viewpoint: Viewpoint = Form("auto"),
    selfie_mirror: bool = Form(False),
    train_after: bool = Form(True),
) -> dict[str, Any]:
    tmp_dir = _JOBS_DIR / f"collect_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(file.filename or "clip.mp4").suffix or ".mp4"
    tmp_path = tmp_dir / f"raw{suffix}"
    with tmp_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        entry = collect_paired_sample(
            str(tmp_path),
            text=text,
            data_dir=_TRAINING_DIR,
            mode=mode,
            viewpoint=viewpoint,
            selfie_mirror=selfie_mirror,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not train_after:
        return {"status": "saved", "sample": entry}

    job_id = uuid.uuid4().hex[:12]
    _update_job(job_id, status="running", stage="Saved sample, starting CTC fine-tune...", progress=10, result=None, error=None)
    _EXECUTOR.submit(_run_train_job, job_id, 12, 400)
    return {"status": "running", "job_id": job_id, "sample": entry}


@app.post("/api/jobs/{job_id}/feedback")
async def api_job_feedback(
    job_id: str,
    text: str = Form(...),
    train_after: bool = Form(True),
    selfie_mirror: bool = Form(False),
) -> dict[str, Any]:
    """Reuse an already-analyzed job's video as labeled training data and fine-tune."""
    safe_id = "".join(ch for ch in job_id if ch.isalnum())
    with _JOBS_LOCK:
        job = _JOBS.get(safe_id)
    if job is None or job.get("status") != "done":
        raise HTTPException(status_code=404, detail="Completed analysis job not found")

    job_dir = _JOBS_DIR / safe_id
    matches = sorted(job_dir.glob("input.*"))
    if not matches:
        raise HTTPException(status_code=404, detail="Uploaded video file is no longer available")

    prev_res = job.get("result") or {}
    mode_val: Mode = prev_res.get("mode_detected", "pencil")
    vp_val: Viewpoint = prev_res.get("viewpoint_detected", "auto")

    try:
        entry = collect_paired_sample(
            str(matches[0]),
            text=text,
            data_dir=_TRAINING_DIR,
            mode=mode_val,
            viewpoint=vp_val,
            selfie_mirror=selfie_mirror,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not train_after:
        return {"status": "saved", "sample": entry}

    train_job_id = uuid.uuid4().hex[:12]
    _update_job(
        train_job_id,
        status="running",
        stage="Saved correction, fine-tuning TrajectoryCTCNet...",
        progress=10,
        result=None,
        error=None,
    )
    _EXECUTOR.submit(_run_train_job, train_job_id, 12, 400)
    return {"status": "running", "job_id": train_job_id, "sample": entry}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    safe_id = "".join(ch for ch in job_id if ch.isalnum())
    with _JOBS_LOCK:
        job = _JOBS.get(safe_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return dict(job)


@app.post("/api/demo")
def api_demo(req: DemoRequest) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job_dir = _JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    in_path = job_dir / "demo_input.mp4"
    out_path = job_dir / "annotated.mp4"
    chosen_mode = "phone" if req.mode == "auto" else req.mode

    if chosen_mode == "phone":
        generate_phone_typing_video(req.text, in_path, opposite=req.opposite)
    elif chosen_mode == "keyboard":
        generate_keyboard_typing_video(req.text, in_path, opposite=req.opposite)
    else:
        generate_pencil_writing_video(req.text, in_path, opposite=req.opposite)

    result = analyze_video(
        video_path=str(in_path),
        mode=chosen_mode,
        viewpoint="opposite" if req.opposite else "direct",
        output_video_path=str(out_path),
        top_k=5,
    )
    payload = result.to_dict()
    payload["job_id"] = job_id
    payload["ground_truth"] = req.text
    payload["annotated_video_url"] = f"/api/jobs/{job_id}/video"
    return payload


@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str) -> FileResponse:
    safe_id = "".join(ch for ch in job_id if ch.isalnum())
    video_path = _JOBS_DIR / safe_id / "annotated.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Annotated video not found")
    return FileResponse(str(video_path), media_type="video/mp4")
