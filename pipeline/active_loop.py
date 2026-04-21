"""Active-learning loop.

For ``K`` iterations:

1. Segment every frame. Use oracle-corrected masks from prior iterations as
   *temporal priors* (this is where the loop closes — prior knowledge from
   human-reviewed frames biases the next segmentation pass).
2. Score uncertainty across the batch.
3. Threshold τ: frames with ``uncertainty > τ`` enter the review queue; the
   rest are auto-accepted.
4. Oracle (synthetic annotator) fixes queued masks.
5. Record per-iteration metrics: auto-accept rate, queue depth, mean IoU,
   uncertainty histogram. Tighten τ for the next iteration.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from pipeline.oracle import Oracle
from pipeline.queue import ReviewItem, ReviewQueue
from pipeline.segmenter import SegResult
from pipeline.uncertainty import iou, score_frames
from pipeline.video import Frame

log = logging.getLogger(__name__)


@dataclass
class IterationMetrics:
    iteration: int
    threshold: float
    n_frames: int
    n_queued: int
    n_auto_accepted: int
    auto_accept_rate: float
    mean_iou_vs_oracle: float
    mean_uncertainty: float
    corrections_applied: int
    uncertainty_values: list[float] = field(default_factory=list)


@dataclass
class FrameRecord:
    frame_id: str
    index: int
    thumb: str
    pred_mask_png: str
    gt_mask_png: str | None
    uncertainty_history: list[float] = field(default_factory=list)
    iou_history: list[float] = field(default_factory=list)
    status_history: list[str] = field(default_factory=list)


def run_loop(
    frames: list[Frame],
    segmenter,
    oracle: Oracle,
    queue: ReviewQueue,
    iterations: int = 5,
    initial_threshold: float = 0.45,
    threshold_schedule: Callable[[int, float], float] = lambda it, t: t,
    on_iteration: Callable[[int, IterationMetrics, list[SegResult]], None] | None = None,
) -> tuple[list[IterationMetrics], list[SegResult]]:
    """Returns per-iteration metrics and the *final* segmentation results."""
    prior_masks: list[np.ndarray | None] = [None] * len(frames)
    is_locked = [False] * len(frames)  # corrected-and-locked frames
    metrics: list[IterationMetrics] = []
    tau = initial_threshold
    results: list[SegResult] = []
    propagate_radius = 2

    for it in range(iterations):
        log.info("iteration %d (tau=%.3f)", it, tau)
        results = []
        for f, prior in zip(frames, prior_masks):
            r = segmenter.segment(f.image, prior_mask=prior)
            results.append(r)

        ubs = score_frames(
            scores=[r.score for r in results],
            score_maps=[r.score_map for r in results],
            masks=[r.mask for r in results],
        )
        unc = np.array([u.combined for u in ubs], dtype=np.float32)

        n_queued = 0
        n_auto = 0
        corrections = 0
        ious = []
        for f, r, u in zip(frames, results, unc):
            already_corrected = (
                f.frame_id in queue.items
                and queue.items[f.frame_id].status == "corrected"
            )
            if already_corrected:
                # Permanent ground-truth prior; do not re-review.
                n_auto += 1
                if f.gt_mask is not None:
                    # Effective mask is the oracle's correction (kept as prior).
                    corrected_mask = prior_masks[f.index]
                    if corrected_mask is None:
                        corrected_mask = f.gt_mask
                    ious.append(iou(corrected_mask.astype(bool), f.gt_mask))
                continue
            if u > tau:
                item = ReviewItem(
                    frame_id=f.frame_id,
                    iteration=it,
                    uncertainty=float(u),
                    reason="high_uncertainty",
                )
                queue.enqueue(item)
                n_queued += 1
                if f.gt_mask is not None:
                    corrected = oracle.correct(f.gt_mask)
                    prior_masks[f.index] = corrected
                    is_locked[f.index] = True
                    queue.mark_corrected(f.frame_id, it)
                    corrections += 1
                    # Propagate the corrected mask to neighbours as a prior
                    # (mimics SAM 2 temporal mask propagation).
                    for d in range(1, propagate_radius + 1):
                        for nbr in (f.index - d, f.index + d):
                            if 0 <= nbr < len(frames) and not is_locked[nbr]:
                                prior_masks[nbr] = corrected
                    ious.append(iou(corrected, f.gt_mask))
                else:
                    ious.append(0.0)
            else:
                n_auto += 1
                queue.mark_auto_accepted(f.frame_id, it)
                prior_masks[f.index] = r.mask
                if f.gt_mask is not None:
                    ious.append(iou(r.mask, f.gt_mask))

        mean_iou = float(np.mean(ious)) if ious else 0.0
        m = IterationMetrics(
            iteration=it,
            threshold=tau,
            n_frames=len(frames),
            n_queued=n_queued,
            n_auto_accepted=n_auto,
            auto_accept_rate=n_auto / max(1, len(frames)),
            mean_iou_vs_oracle=mean_iou,
            mean_uncertainty=float(unc.mean()),
            corrections_applied=corrections,
            uncertainty_values=unc.round(4).tolist(),
        )
        metrics.append(m)
        if on_iteration is not None:
            on_iteration(it, m, results)

        tau = threshold_schedule(it, tau)

    queue.save()
    return metrics, results
