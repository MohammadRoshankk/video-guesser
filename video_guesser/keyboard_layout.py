"""Physical & virtual QWERTY keyboard geometry and tap likelihood models."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import TapObservation

LETTERS = "abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class KeySpec:
    char: str
    x: float
    y: float
    row: int
    finger: str
    half_width: float = 0.048
    half_height: float = 0.12


# Standard staggered QWERTY layout in normalized [0, 1] x [0, 1] coordinates.
_ROW0 = [("q", "L_pinky"), ("w", "L_ring"), ("e", "L_middle"), ("r", "L_index"), ("t", "L_index"),
         ("y", "R_index"), ("u", "R_index"), ("i", "R_middle"), ("o", "R_ring"), ("p", "R_pinky")]
_ROW1 = [("a", "L_pinky"), ("s", "L_ring"), ("d", "L_middle"), ("f", "L_index"), ("g", "L_index"),
         ("h", "R_index"), ("j", "R_index"), ("k", "R_middle"), ("l", "R_ring")]
_ROW2 = [("z", "L_pinky"), ("x", "L_ring"), ("c", "L_middle"), ("v", "L_index"), ("b", "L_index"),
         ("n", "R_index"), ("m", "R_index")]


def _build_qwerty_keys() -> dict[str, KeySpec]:
    keys: dict[str, KeySpec] = {}
    for idx, (ch, finger) in enumerate(_ROW0):
        keys[ch] = KeySpec(ch, x=(idx + 0.5) / 10.0, y=0.16, row=0, finger=finger)
    for idx, (ch, finger) in enumerate(_ROW1):
        keys[ch] = KeySpec(ch, x=(idx + 0.85) / 10.0, y=0.44, row=1, finger=finger)
    for idx, (ch, finger) in enumerate(_ROW2):
        keys[ch] = KeySpec(ch, x=(idx + 1.55) / 10.0, y=0.72, row=2, finger=finger)
    keys[" "] = KeySpec(" ", x=0.50, y=0.94, row=3, finger="thumb", half_width=0.26, half_height=0.09)
    return keys


QWERTY_KEYS: dict[str, KeySpec] = _build_qwerty_keys()

# Typical home-row rest coordinates per finger (for self-calibrated keyboard inference).
HOME_ROW_FINGER_ANCHORS: dict[str, tuple[float, float]] = {
    "L_pinky": QWERTY_KEYS["a"].x,
    "L_ring": QWERTY_KEYS["s"].x,
    "L_middle": QWERTY_KEYS["d"].x,
    "L_index": QWERTY_KEYS["f"].x,
    "R_index": QWERTY_KEYS["j"].x,
    "R_middle": QWERTY_KEYS["k"].x,
    "R_ring": QWERTY_KEYS["l"].x,
    "R_pinky": 0.94,
    "thumb": 0.50,
}


def _distance_to_key(x: float, y: float, key: KeySpec) -> tuple[float, float]:
    """Return (dx, dy) from (x, y) to the key center (clamped along wide keys like space)."""
    if key.char == " ":
        clamped_x = min(max(x, key.x - key.half_width + 0.04), key.x + key.half_width - 0.04)
        return x - clamped_x, y - key.y
    return x - key.x, y - key.y


def score_tap_keys(
    obs: TapObservation,
    include_space: bool = True,
    finger_prior_strength: float = 1.2,
) -> dict[str, float]:
    """Compute normalized log-probabilities over keys for a single TapObservation."""
    sx = max(obs.sigma_x, 0.04)
    sy = max(obs.sigma_y, 0.06)

    raw_logs: dict[str, float] = {}
    for ch, spec in QWERTY_KEYS.items():
        if ch == " " and not include_space:
            continue
        dx, dy = _distance_to_key(obs.norm_x, obs.norm_y, spec)
        ll = -0.5 * ((dx / sx) ** 2 + (dy / sy) ** 2)

        # Gentle prior boost when finger identity matches touch-typing layout.
        if obs.finger_id is not None:
            if obs.finger_id == spec.finger:
                ll += finger_prior_strength
            elif obs.finger_id.startswith("L_") and spec.finger.startswith("R_"):
                ll -= finger_prior_strength * 1.4
            elif obs.finger_id.startswith("R_") and spec.finger.startswith("L_"):
                ll -= finger_prior_strength * 1.4
            elif obs.finger_id == "thumb" and ch != " ":
                # Phone thumb typing uses thumbs for all letters; keyboard thumb mostly hits space.
                if obs.source == "finger_kinematics":
                    ll -= 0.8

        # Spacebar sits on the distinct bottom row (y=0.94); penalize spurious space above y=0.82.
        if ch == " " and obs.norm_y < 0.82:
            ll -= 1.35 * ((0.82 - obs.norm_y) / 0.30 + 0.4)

        raw_logs[ch] = ll

    max_ll = max(raw_logs.values())
    sum_exp = sum(math.exp(v - max_ll) for v in raw_logs.values())
    log_z = max_ll + math.log(sum_exp)
    return {ch: v - log_z for ch, v in raw_logs.items()}


def top_k_keys(log_probs: dict[str, float], k: int = 4) -> list[tuple[str, float]]:
    """Return top-k (char, probability) pairs sorted descending."""
    ranked = sorted(log_probs.items(), key=lambda kv: kv[1], reverse=True)[:k]
    return [(ch, round(math.exp(lp), 4)) for ch, lp in ranked]
