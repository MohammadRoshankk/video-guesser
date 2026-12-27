"""Trainable PyTorch 1D-CNN + BiGRU + CTC sequence-to-text model and Trie decoder."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..keyboard_layout import LETTERS
from ..language_decoder import _phrase_coherence_bonus, get_lexicon_trie
from ..types import PredictionCandidate
from .features import FEATURE_DIM

CTC_BLANK = "<blank>"
CTC_VOCAB: list[str] = [CTC_BLANK] + list(LETTERS) + [" "]
CHAR_TO_IDX: dict[str, int] = {ch: idx for idx, ch in enumerate(CTC_VOCAB)}
IDX_TO_CHAR: dict[int, str] = {idx: ch for idx, ch in enumerate(CTC_VOCAB)}

DEFAULT_CTC_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "trajectory_ctc.pt"


class TrajectoryCTCNet(nn.Module):
    """Lightweight temporal Conv1d + BiGRU network mapping `(B, T, F)` kinematics to CTC log-probs."""

    def __init__(
        self,
        in_dim: int = FEATURE_DIM,
        conv_channels: int = 96,
        hidden_size: int = 128,
        num_layers: int = 2,
        vocab_size: int = len(CTC_VOCAB),
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.conv_channels = conv_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.vocab_size = vocab_size

        self.stem = nn.Sequential(
            nn.Conv1d(in_dim, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.rnn = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.15 if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return log-probabilities of shape `(B, T, vocab_size)`."""
        z = self.stem(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(z)
        logits = self.head(h)
        return torch.log_softmax(logits, dim=-1)


def _logsumexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    beam_width: int = 32,
    top_k: int = 5,
    lexicon_bonus: float = 0.65,
) -> list[PredictionCandidate]:
    """Decode `(T, V)` CTC log-probabilities using prefix beam search + English Trie scoring."""
    t_steps, vocab_size = log_probs.shape
    if t_steps == 0:
        return []

    trie = get_lexicon_trie()
    # Map prefix string -> (p_blank, p_non_blank)
    beams: dict[str, tuple[float, float]] = {"": (0.0, -math.inf)}

    # Greedy collapse for diagnostic raw_sequence.
    greedy_ids = np.argmax(log_probs, axis=1)
    raw_chars: list[str] = []
    prev_id = -1
    for gid in greedy_ids:
        idx = int(gid)
        if idx != 0 and idx != prev_id:
            raw_chars.append(IDX_TO_CHAR.get(idx, ""))
        prev_id = idx
    raw_seq = "".join(raw_chars).strip()

    for t in range(t_steps):
        lp_t = log_probs[t]
        p_b_t = float(lp_t[0])
        # Prune per-timestep expansion to top-6 non-blank symbols for fast decoding.
        top_syms = np.argsort(lp_t[1:])[::-1][:6] + 1
        next_beams: dict[str, list[float]] = defaultdict(lambda: [-math.inf, -math.inf])

        for prefix, (pb, pnb) in beams.items():
            p_tot = _logsumexp(pb, pnb)
            # Extend with blank.
            next_beams[prefix][0] = _logsumexp(next_beams[prefix][0], p_tot + p_b_t)

            last_ch = prefix[-1] if prefix else ""
            for sym_id in top_syms:
                ch = IDX_TO_CHAR[int(sym_id)]
                p_ch = float(lp_t[int(sym_id)])
                if p_ch < -9.0:
                    continue
                if ch == " " and (not prefix or last_ch == " "):
                    continue

                if ch == last_ch:
                    # Repeat same character only via previous blank, or keep prefix via non-blank.
                    next_beams[prefix][1] = _logsumexp(next_beams[prefix][1], pnb + p_ch)
                    new_p = prefix + ch
                    next_beams[new_p][1] = _logsumexp(next_beams[new_p][1], pb + p_ch)
                else:
                    new_p = prefix + ch
                    next_beams[new_p][1] = _logsumexp(next_beams[new_p][1], p_tot + p_ch)

        scored: list[tuple[float, str, tuple[float, float]]] = []
        for pref, (nb, nnb) in next_beams.items():
            tot = _logsumexp(nb, nnb)
            scored.append((tot, pref, (nb, nnb)))
        scored.sort(key=lambda item: item[0], reverse=True)
        beams = {pref: pair for _, pref, pair in scored[:beam_width]}

    # Re-rank completed beam strings using English lexicon + phrase coherence.
    final_scored: list[tuple[float, str]] = []
    for pref, (pb, pnb) in beams.items():
        clean = " ".join(pref.strip().split())
        if not clean:
            continue
        ctc_score = _logsumexp(pb, pnb)
        lex_score = 0.0
        for word in clean.split(" "):
            node = trie
            ok = True
            for ch in word:
                node = node.get(ch)
                if node is None:
                    ok = False
                    break
            if ok and "$" in node:
                zipf = float(node["$"])
                lex_score += lexicon_bonus * (0.45 * (zipf - 3.0) + 0.55 * len(word))
            else:
                lex_score -= lexicon_bonus * 2.5
        total_score = ctc_score + lex_score + _phrase_coherence_bonus(clean)
        final_scored.append((total_score, clean))

    final_scored.sort(key=lambda x: x[0], reverse=True)
    top = final_scored[:top_k]
    if not top:
        return [PredictionCandidate(text=raw_seq, score=0.0, confidence=0.1, raw_sequence=raw_seq)] if raw_seq else []

    max_s = top[0][0]
    exps = [math.exp(max(s - max_s, -30.0)) for s, _ in top]
    denom = sum(exps) or 1.0
    return [
        PredictionCandidate(
            text=txt,
            score=round(s, 3),
            confidence=round(e / denom, 4),
            raw_sequence=raw_seq,
            details={"source": "trajectory_ctc"},
        )
        for (s, txt), e in zip(top, exps)
    ]


def load_ctc_model(
    model_path: str | Path | None = None,
    device: str = "cpu",
) -> TrajectoryCTCNet | None:
    """Load trained `TrajectoryCTCNet` checkpoint if present on disk."""
    path = Path(model_path) if model_path is not None else DEFAULT_CTC_MODEL_PATH
    if not path.exists():
        return None
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    model = TrajectoryCTCNet(
        in_dim=int(ckpt.get("in_dim", FEATURE_DIM)),
        conv_channels=int(ckpt.get("conv_channels", 96)),
        hidden_size=int(ckpt.get("hidden_size", 128)),
        num_layers=int(ckpt.get("num_layers", 2)),
        vocab_size=int(ckpt.get("vocab_size", len(CTC_VOCAB))),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def predict_with_ctc(
    features: np.ndarray,
    model: TrajectoryCTCNet | None = None,
    model_path: str | Path | None = None,
    top_k: int = 5,
) -> list[PredictionCandidate]:
    """Run neural CTC inference on `(T, 12)` features and decode top-K hypotheses."""
    if len(features) < 4:
        return []
    net = model or load_ctc_model(model_path=model_path)
    if net is None:
        return []

    x = torch.from_numpy(features.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        log_probs = net(x).squeeze(0).cpu().numpy()
    return ctc_prefix_beam_search(log_probs, top_k=top_k)
