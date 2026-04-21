"""Per-frame uncertainty.

Three raw (un-normalized) signals combined as a weighted sum so that
iteration-over-iteration mask-quality improvements actually *lower*
uncertainty (min-max normalization would hide that).

1. **Score margin** — ``1 - score`` from the segmenter (already in [0, 1]).
2. **Boundary entropy** — mean Shannon entropy of the score map inside a
   dilation band around the predicted mask edge; scaled to [0, 1].
3. **Temporal IoU drop** — ``1 - IoU(mask_t, mask_{t-1})``; already in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Max Shannon entropy for a Bernoulli variable is log(2) ≈ 0.693.
_MAX_H = float(np.log(2.0))


@dataclass
class UncertaintyBreakdown:
    score_margin: float
    boundary_entropy: float
    temporal_drop: float
    combined: float


def _entropy(p: np.ndarray) -> np.ndarray:
    eps = 1e-8
    p = np.clip(p, eps, 1 - eps)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _boundary_band(mask: np.ndarray, width: int = 3) -> np.ndarray:
    from scipy.ndimage import binary_dilation, binary_erosion

    outer = binary_dilation(mask, iterations=width)
    inner = binary_erosion(mask, iterations=width)
    return outer & (~inner)


def boundary_entropy(score_map: np.ndarray, mask: np.ndarray) -> float:
    band = _boundary_band(mask) if mask.any() else np.ones_like(mask, dtype=bool)
    if not band.any():
        return 0.0
    h = float(_entropy(score_map[band]).mean())
    return h / _MAX_H


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float((a & b).sum())
    union = float((a | b).sum())
    return inter / max(1.0, union)


def score_frames(
    scores: Sequence[float],
    score_maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    weights: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> list[UncertaintyBreakdown]:
    assert len(scores) == len(score_maps) == len(masks)
    n = len(scores)
    margins = np.array([1.0 - s for s in scores], dtype=np.float32)
    entropies = np.array(
        [boundary_entropy(sm, m) for sm, m in zip(score_maps, masks)], dtype=np.float32
    )
    drops = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        drops[i] = 1.0 - iou(masks[i], masks[i - 1])
    if n > 1:
        drops[0] = float(drops[1])

    w_m, w_e, w_d = weights
    combined = np.clip(w_m * margins + w_e * entropies + w_d * drops, 0.0, 1.0)

    return [
        UncertaintyBreakdown(
            score_margin=float(margins[i]),
            boundary_entropy=float(entropies[i]),
            temporal_drop=float(drops[i]),
            combined=float(combined[i]),
        )
        for i in range(n)
    ]
