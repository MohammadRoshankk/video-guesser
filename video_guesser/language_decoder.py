"""Probabilistic Trie + Word-Frequency Beam Search decoder for noisy visual sequences."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

from wordfreq import top_n_list, zipf_frequency

from .keyboard_layout import score_tap_keys, top_k_keys
from .types import PredictionCandidate, TapObservation

_END = "$"
_ALPHA_RE = re.compile(r"^[a-z]+$")

# Lightweight English bigram prior for phrase-level reranking of decoded candidates.
_COMMON_BIGRAMS: set[tuple[str, str]] = {
    ("i", "am"), ("i", "will"), ("i", "have"), ("i", "want"), ("i", "need"), ("i", "think"),
    ("i", "love"), ("i", "like"), ("i", "see"), ("i", "know"), ("you", "are"), ("are", "you"),
    ("how", "are"), ("how", "is"), ("what", "is"), ("who", "is"), ("where", "is"), ("this", "is"),
    ("that", "is"), ("it", "is"), ("we", "are"), ("they", "are"), ("hello", "world"),
    ("good", "morning"), ("good", "night"), ("thank", "you"), ("see", "you"), ("in", "the"),
    ("on", "the"), ("at", "the"), ("to", "the"), ("of", "the"), ("for", "the"), ("and", "the"),
    ("can", "you"), ("do", "you"), ("did", "you"), ("will", "you"), ("my", "name"), ("name", "is"),
}


def _phrase_coherence_bonus(text: str) -> float:
    words = text.split()
    if len(words) < 2:
        return 0.0
    bonus = 0.0
    for i in range(1, len(words)):
        if (words[i - 1], words[i]) in _COMMON_BIGRAMS:
            bonus += 1.25
    return bonus


@lru_cache(maxsize=1)
def get_lexicon_trie(vocab_size: int = 80000) -> dict:
    """Build a cached character Trie over English words weighted by Zipf log-frequency."""
    root: dict = {}
    words = list(top_n_list("en", vocab_size))
    # Ensure essential short words are always present.
    for essential in ("a", "i", "ok", "hi", "hey", "yes", "no"):
        if essential not in words:
            words.append(essential)

    for word in words:
        w = word.lower().strip()
        if not _ALPHA_RE.match(w):
            continue
        if len(w) == 1 and w not in ("a", "i"):
            continue
        freq = zipf_frequency(w, "en")
        if freq < 2.0 and w not in ("a", "i"):
            continue
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        # Keep highest frequency if seen twice.
        node[_END] = max(node.get(_END, -10.0), float(freq))
    return root


@dataclass
class _BeamState:
    score: float
    text: str
    node: dict
    current_word: str
    word_count: int = 0
    raw_mode: bool = False


def _word_completion_bonus(word: str, node: dict) -> float:
    """Reward completing frequent English words while discouraging over-splitting long words."""
    zipf = node.get(_END)
    if zipf is None:
        return -8.0
    length_bonus = 0.55 * len(word)
    word_insertion_cost = -1.6
    return 0.35 * (zipf - 3.6) + length_bonus + word_insertion_cost


def decode_key_probabilities(
    step_log_probs: list[dict[str, float]],
    top_k: int = 5,
    beam_width: int = 120,
    allow_implicit_spaces: bool = True,
    step_gap_ratios: list[float] | None = None,
) -> list[PredictionCandidate]:
    """Decode a sequence of per-step character log-prob dicts into ranked text hypotheses."""
    if not step_log_probs:
        return []

    trie = get_lexicon_trie()
    beams: list[_BeamState] = [_BeamState(score=0.0, text="", node=trie, current_word="")]
    raw_beams: list[tuple[float, str]] = [(0.0, "")]

    for idx, lp in enumerate(step_log_probs):
        # Consider top characters at each step for fast, clean beam expansion.
        sorted_chars = sorted(lp.items(), key=lambda kv: kv[1], reverse=True)
        letter_candidates = [(ch, v) for ch, v in sorted_chars if ch != " "][:10]
        space_lp = lp.get(" ", -6.0)

        gap_ratio = step_gap_ratios[idx] if (step_gap_ratios and idx < len(step_gap_ratios)) else 1.0
        implicit_space_penalty = -1.6 if gap_ratio > 1.65 else -3.6

        next_beams: dict[tuple[str, str], _BeamState] = {}

        def _push(state: _BeamState) -> None:
            key = (state.text, state.current_word)
            prev = next_beams.get(key)
            if prev is None or state.score > prev.score:
                next_beams[key] = state

        for st in beams:
            # 1. Explicit space character at this step (finishes current word).
            if st.current_word and _END in st.node and " " in lp:
                bonus = _word_completion_bonus(st.current_word, st.node)
                _push(
                    _BeamState(
                        score=st.score + space_lp + bonus,
                        text=(st.text + " " + st.current_word).strip(),
                        node=trie,
                        current_word="",
                        word_count=st.word_count + 1,
                    )
                )

            # 2. Extend current word inside Trie.
            for ch, ch_lp in letter_candidates:
                child = st.node.get(ch)
                if child is not None:
                    _push(
                        _BeamState(
                            score=st.score + ch_lp,
                            text=st.text,
                            node=child,
                            current_word=st.current_word + ch,
                            word_count=st.word_count,
                        )
                    )

                # 3. Implicit word boundary (missed space tap or pause-delimited word).
                if allow_implicit_spaces and st.current_word and _END in st.node:
                    root_child = trie.get(ch)
                    if root_child is not None:
                        bonus = _word_completion_bonus(st.current_word, st.node)
                        _push(
                            _BeamState(
                                score=st.score + ch_lp + bonus + implicit_space_penalty,
                                text=(st.text + " " + st.current_word).strip(),
                                node=root_child,
                                current_word=ch,
                                word_count=st.word_count + 1,
                            )
                        )

        if not next_beams:
            # Fallback: allow unconstrained character continuation so decoding never stalls.
            for st in beams[:20]:
                for ch, ch_lp in letter_candidates[:3]:
                    _push(
                        _BeamState(
                            score=st.score + ch_lp - 4.0,
                            text=st.text,
                            node=trie,
                            current_word=st.current_word + ch,
                            word_count=st.word_count,
                            raw_mode=True,
                        )
                    )

        beams = sorted(next_beams.values(), key=lambda b: b.score, reverse=True)[:beam_width]

        # Maintain unconstrained top-1 raw sequence for comparison / OOV fallback.
        best_ch, best_lp = sorted_chars[0]
        raw_beams = [(s + best_lp, txt + best_ch) for s, txt in raw_beams[:1]]

    # Finalize trailing incomplete words.
    finalized: dict[str, _BeamState] = {}
    for st in beams:
        if st.current_word:
            if _END in st.node:
                bonus = _word_completion_bonus(st.current_word, st.node)
                final_text = (st.text + " " + st.current_word).strip()
                final_score = st.score + bonus
            else:
                # Incomplete / OOV trailing word penalized vs. valid dictionary completion.
                final_text = (st.text + " " + st.current_word).strip()
                final_score = st.score - 6.5
        else:
            final_text = st.text.strip()
            final_score = st.score

        if not final_text:
            continue
        final_score += _phrase_coherence_bonus(final_text)
        prev = finalized.get(final_text)
        if prev is None or final_score > prev.score:
            finalized[final_text] = _BeamState(
                score=final_score,
                text=final_text,
                node=trie,
                current_word="",
                word_count=st.word_count,
            )

    ranked = sorted(finalized.values(), key=lambda b: b.score, reverse=True)[:top_k]
    if not ranked:
        raw_txt = raw_beams[0][1].strip() if raw_beams else ""
        return [PredictionCandidate(text=raw_txt, score=0.0, confidence=0.1, raw_sequence=raw_txt)]

    # Convert log-scores to relative softmax confidence across top candidates.
    max_s = ranked[0].score
    exps = [math.exp(max(b.score - max_s, -30.0)) for b in ranked]
    total = sum(exps) or 1.0
    raw_seq = raw_beams[0][1].strip() if raw_beams else ""

    return [
        PredictionCandidate(
            text=b.text,
            score=round(b.score, 3),
            confidence=round(e / total, 4),
            raw_sequence=raw_seq,
            details={"word_count": len(b.text.split())},
        )
        for b, e in zip(ranked, exps)
    ]


def decode_tap_observations(
    taps: list[TapObservation],
    top_k: int = 5,
    include_space: bool = True,
    allow_implicit_spaces: bool = True,
) -> list[PredictionCandidate]:
    """Score tap observations against QWERTY layout and decode top-K hypotheses."""
    if not taps:
        return []

    step_log_probs: list[dict[str, float]] = []
    dts = [taps[i].timestamp_s - taps[i - 1].timestamp_s for i in range(1, len(taps))]
    median_dt = sorted(dts)[len(dts) // 2] if dts else 0.25
    median_dt = max(median_dt, 0.08)

    gap_ratios: list[float] = [1.0]
    for i, obs in enumerate(taps):
        lp = score_tap_keys(obs, include_space=include_space)
        obs.top_keys = top_k_keys(lp, k=4)
        step_log_probs.append(lp)
        if i > 0:
            gap_ratios.append((obs.timestamp_s - taps[i - 1].timestamp_s) / median_dt)

    return decode_key_probabilities(
        step_log_probs,
        top_k=top_k,
        allow_implicit_spaces=allow_implicit_spaces,
        step_gap_ratios=gap_ratios,
    )
