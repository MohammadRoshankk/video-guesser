"""Computer-vision modules for silent motion extraction."""

from .hand_tracker import extract_keyboard_taps
from .pencil_tracker import extract_pencil_trajectory
from .phone_tracker import extract_phone_taps
from .shake import detect_impulse_peaks, extract_shake_signal
from .stabilizer import load_video_frames, stabilize_frames

__all__ = [
    "detect_impulse_peaks",
    "extract_keyboard_taps",
    "extract_pencil_trajectory",
    "extract_phone_taps",
    "extract_shake_signal",
    "load_video_frames",
    "stabilize_frames",
]
