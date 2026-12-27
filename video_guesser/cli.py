"""Command-line interface for silent video-to-text guessing, model training, and web UI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .handwriting.trocr_ocr import download_trocr_model
from .ml.train import collect_paired_sample, train_ctc_model
from .ml.trocr_train import train_trocr_model
from .pipeline import analyze_video
from .synthetic import (
    generate_keyboard_typing_video,
    generate_pencil_writing_video,
    generate_phone_typing_video,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="video-guesser",
        description="Guess typed or handwritten text from silent video (shake, phone, finger, pencil motion).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze a silent video file and print top-K guesses")
    p_analyze.add_argument("video", type=str, help="Path to input video file")
    p_analyze.add_argument("--mode", choices=["auto", "phone", "keyboard", "pencil"], default="auto")
    p_analyze.add_argument("--viewpoint", choices=["auto", "direct", "opposite"], default="auto")
    p_analyze.add_argument("--selfie-mirror", action="store_true", help="Un-mirror horizontally flipped front/selfie video")
    p_analyze.add_argument("--use-trocr", action="store_true", help="Enable HuggingFace TrOCR neural handwriting OCR")
    p_analyze.add_argument("--no-ctc", action="store_true", help="Disable trained TrajectoryCTCNet neural decoder")
    p_analyze.add_argument("--top-k", type=int, default=5)
    p_analyze.add_argument("--out-video", type=str, default=None, help="Optional annotated MP4 output path")
    p_analyze.add_argument("--out-json", type=str, default=None, help="Optional full JSON report output path")

    p_collect = sub.add_parser("collect", help="Add a labeled (video, text) sample to the training dataset")
    p_collect.add_argument("video", type=str, help="Path to silent training video")
    p_collect.add_argument("--text", type=str, required=True, help="Exact text written/typed in the video")
    p_collect.add_argument("--mode", choices=["auto", "phone", "keyboard", "pencil"], default="pencil")
    p_collect.add_argument("--viewpoint", choices=["auto", "direct", "opposite"], default="auto")
    p_collect.add_argument("--selfie-mirror", action="store_true")
    p_collect.add_argument("--data-dir", type=str, default="training_data")

    p_train = sub.add_parser("train", help="Train or fine-tune TrajectoryCTCNet on paired videos + synthetic data")
    p_train.add_argument("--data-dir", type=str, default="training_data")
    p_train.add_argument("--out-model", type=str, default="models/trajectory_ctc.pt")
    p_train.add_argument("--epochs", type=int, default=18)
    p_train.add_argument("--synthetic", type=int, default=600)
    p_train.add_argument("--fresh", action="store_true", help="Train from scratch instead of resuming checkpoint")

    p_train_trocr = sub.add_parser("train-trocr", help="Fine-tune lightweight TrOCR encoder on distorted virtual ink + paired clips")
    p_train_trocr.add_argument("--data-dir", type=str, default="training_data")
    p_train_trocr.add_argument("--out-dir", type=str, default="models/trocr_camera_ink")
    p_train_trocr.add_argument("--epochs", type=int, default=3)
    p_train_trocr.add_argument("--synthetic", type=int, default=160)

    sub.add_parser("download-trocr", help="Download and cache HuggingFace microsoft/trocr-small-handwritten")

    p_demo = sub.add_parser("demo", help="Generate a synthetic silent video and analyze it end-to-end")
    p_demo.add_argument("--mode", choices=["phone", "keyboard", "pencil"], default="phone")
    p_demo.add_argument("--text", type=str, default="hello world")
    p_demo.add_argument("--opposite", action="store_true", default=True)
    p_demo.add_argument("--out-dir", type=str, default="demo_outputs")

    p_serve = sub.add_parser("serve", help="Launch the FastAPI web dashboard")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "analyze":
        res = analyze_video(
            video_path=args.video,
            mode=args.mode,
            viewpoint=args.viewpoint,
            output_video_path=args.out_video,
            top_k=args.top_k,
            selfie_mirror=args.selfie_mirror,
            use_ctc=not args.no_ctc,
            use_trocr=args.use_trocr,
        )
        print(f"Detected Mode: {res.mode_detected} | Viewpoint: {res.viewpoint_detected}")
        print(f"Duration: {res.duration_s}s ({res.frame_count} frames @ {res.fps} FPS)")
        print("Top Guesses:")
        for idx, cand in enumerate(res.predictions, start=1):
            print(f"  {idx}. {cand.text!r} (confidence={cand.confidence:.1%}, score={cand.score})")
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
            print(f"Saved JSON report: {args.out_json}")
        if res.annotated_video_path:
            print(f"Saved annotated video: {res.annotated_video_path}")

    elif args.command == "collect":
        entry = collect_paired_sample(
            video_path=args.video,
            text=args.text,
            data_dir=args.data_dir,
            mode=args.mode,
            viewpoint=args.viewpoint,
            selfie_mirror=args.selfie_mirror,
        )
        print(f"Saved paired sample {entry['id']}: {entry['text']!r} ({entry['frames']} frames)")

    elif args.command == "train":
        def _log_ep(ep: int, tr_loss: float, val_loss: float) -> None:
            print(f"  Epoch {ep:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

        summary = train_ctc_model(
            data_dir=args.data_dir,
            out_model_path=args.out_model,
            epochs=args.epochs,
            synthetic_samples=args.synthetic,
            resume=not args.fresh,
            progress_callback=_log_ep,
        )
        print(
            f"Saved CTC model -> {summary.model_path} "
            f"(real={summary.real_samples}, synth={summary.synthetic_samples}, val_loss={summary.val_loss})"
        )

    elif args.command == "train-trocr":
        def _log_trocr(ep: int, tr_loss: float, val_loss: float) -> None:
            print(f"  TrOCR Epoch {ep:02d}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

        summary = train_trocr_model(
            data_dir=args.data_dir,
            out_model_dir=args.out_dir,
            epochs=args.epochs,
            synthetic_samples=args.synthetic,
            progress_callback=_log_trocr,
        )
        print(
            f"Saved adapted TrOCR -> {summary.model_dir} "
            f"(real_items={summary.real_samples}, synth={summary.synthetic_samples}, val_loss={summary.val_loss})"
        )

    elif args.command == "download-trocr":
        print("Downloading microsoft/trocr-small-handwritten...")
        ok = download_trocr_model()
        print("TrOCR ready!" if ok else "Failed to download TrOCR model.")

    elif args.command == "demo":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        in_vid = out_dir / f"demo_{args.mode}.mp4"
        ann_vid = out_dir / f"demo_{args.mode}_annotated.mp4"

        if args.mode == "phone":
            generate_phone_typing_video(args.text, in_vid, opposite=args.opposite)
        elif args.mode == "keyboard":
            generate_keyboard_typing_video(args.text, in_vid, opposite=args.opposite)
        else:
            generate_pencil_writing_video(args.text, in_vid, opposite=args.opposite)

        res = analyze_video(
            str(in_vid),
            mode=args.mode,
            viewpoint="opposite" if args.opposite else "direct",
            output_video_path=str(ann_vid),
        )
        print(f"Ground Truth: {args.text!r}")
        for idx, cand in enumerate(res.predictions, start=1):
            print(f"  {idx}. {cand.text!r} (confidence={cand.confidence:.1%})")
        print(f"Annotated video written to: {ann_vid}")

    elif args.command == "serve":
        import uvicorn

        uvicorn.run("video_guesser.web.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
