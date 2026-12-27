"""Core data types for silent video-to-text inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Mode = Literal["auto", "phone", "keyboard", "pencil"]
Viewpoint = Literal["auto", "direct", "opposite"]


@dataclass
class FrameSignal:
    """Per-frame kinematic and micro-shake telemetry extracted without audio."""

    frame_idx: int
    timestamp_s: float
    shake_energy: float = 0.0
    phone_pitch_vel: float = 0.0
    phone_roll_vel: float = 0.0
    phone_recoil_z: float = 0.0
    finger_vel_y: float = 0.0
    finger_speed: float = 0.0
    pencil_speed: float = 0.0
    pencil_pen_down: bool = False
    camera_motion_px: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TapObservation:
    """A detected silent tap event mapped into normalized keyboard/screen space."""

    frame_idx: int
    timestamp_s: float
    norm_x: float
    norm_y: float
    sigma_x: float = 0.14
    sigma_y: float = 0.22
    source: str = "kinematic"
    finger_id: str | None = None
    impulse_strength: float = 1.0
    top_keys: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrokePoint:
    """A point in a reconstructed pencil/pen trajectory."""

    frame_idx: int
    timestamp_s: float
    x: float
    y: float
    pen_down: bool
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PredictionCandidate:
    """A ranked text hypothesis produced by decoding visual motion."""

    text: str
    score: float
    confidence: float
    raw_sequence: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Full output of silent video-to-text analysis."""

    mode_requested: Mode
    mode_detected: str
    viewpoint_requested: Viewpoint
    viewpoint_detected: str
    fps: float
    frame_count: int
    duration_s: float
    predictions: list[PredictionCandidate]
    tap_events: list[TapObservation] = field(default_factory=list)
    signals: list[FrameSignal] = field(default_factory=list)
    pencil_points: list[StrokePoint] = field(default_factory=list)
    annotated_video_path: str | None = None
    virtual_ink_image_b64: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_requested": self.mode_requested,
            "mode_detected": self.mode_detected,
            "viewpoint_requested": self.viewpoint_requested,
            "viewpoint_detected": self.viewpoint_detected,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
            "predictions": [p.to_dict() for p in self.predictions],
            "tap_events": [t.to_dict() for t in self.tap_events],
            "signals": [s.to_dict() for s in self.signals],
            "pencil_points": [p.to_dict() for p in self.pencil_points],
            "annotated_video_path": self.annotated_video_path,
            "virtual_ink_image_b64": self.virtual_ink_image_b64,
            "diagnostics": self.diagnostics,
        }
