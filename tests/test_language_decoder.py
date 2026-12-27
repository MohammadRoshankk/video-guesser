"""Unit tests for QWERTY key scoring and Trie+wordfreq beam search decoding."""

from __future__ import annotations

import numpy as np

from video_guesser.keyboard_layout import QWERTY_KEYS
from video_guesser.language_decoder import decode_tap_observations
from video_guesser.types import TapObservation


def test_decode_noisy_phone_taps_recovers_phrase() -> None:
    rng = np.random.default_rng(7)
    target = "hello world"
    taps: list[TapObservation] = []

    for idx, ch in enumerate(target):
        spec = QWERTY_KEYS[ch]
        # Inject realistic opposite-view spatial noise (~0.08 in normalized keyboard space).
        nx = float(np.clip(spec.x + rng.normal(0.0, 0.065), 0.04, 0.96))
        ny = float(np.clip(spec.y + rng.normal(0.0, 0.095), 0.08, 0.96))
        taps.append(
            TapObservation(
                frame_idx=idx * 15 + 10,
                timestamp_s=round((idx * 15 + 10) / 60.0, 4),
                norm_x=nx,
                norm_y=ny,
                sigma_x=0.14,
                sigma_y=0.22,
                source="phone_torque",
            )
        )

    preds = decode_tap_observations(taps, top_k=5)
    assert preds
    top_texts = [p.text for p in preds[:3]]
    assert "hello world" in top_texts


def test_decode_handles_missed_space_via_timing_gap() -> None:
    target = "good morning"
    taps: list[TapObservation] = []
    t_cur = 0.2
    for idx, ch in enumerate(target):
        if ch == " ":
            # Simulate missed spacebar tap with slightly longer pause before next word.
            t_cur += 0.35
            continue
        spec = QWERTY_KEYS[ch]
        taps.append(
            TapObservation(
                frame_idx=int(round(t_cur * 60.0)),
                timestamp_s=round(t_cur, 4),
                norm_x=spec.x,
                norm_y=spec.y,
                sigma_x=0.12,
                sigma_y=0.18,
                source="finger_kinematics",
            )
        )
        t_cur += 0.18

    preds = decode_tap_observations(taps, top_k=5, allow_implicit_spaces=True)
    assert preds
    assert any(p.text == "good morning" for p in preds[:3])
