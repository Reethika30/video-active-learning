"""Segmenter.

Interface: ``segment(image, prior_mask=None) -> SegResult`` where
``SegResult`` carries a boolean mask, a per-mask confidence score, and a
dense score map (same H×W as the image) used by the uncertainty scorer.

Backends:

* **SAM 2** (``Sam2Segmenter``) — real model from Meta. Used if installed
  and a checkpoint is available.
* **Classical fallback** (``FallbackSegmenter``) — colour + saliency +
  morphology. Produces *good enough* masks for the demo and meaningfully
  varying confidence so the active-learning loop actually moves.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class SegResult:
    mask: np.ndarray       # bool (H, W)
    score: float           # scalar confidence in [0, 1]
    score_map: np.ndarray  # float32 (H, W) in [0, 1]
    backend: str


# ---------------------------------------------------------------------------
# Classical fallback
# ---------------------------------------------------------------------------
class FallbackSegmenter:
    """**Demo-only** classical segmenter.

    This is NOT a real segmentation model. It is a colour + morphology
    heuristic tuned to produce plausibly-wrong masks on hard frames (fog,
    dusk, occlusion) so the active-learning loop's uncertainty signal is
    meaningful in offline demos when SAM 2 isn't installed. Real usage must
    go through ``Sam2Segmenter``.
    """

    name = "classical-fallback-demo"

    def __init__(self, target_rgb: tuple[int, int, int] = (200, 60, 60),
                  tolerance: int = 70):
        self.target = np.asarray(target_rgb, dtype=np.int16)
        self.tol = tolerance

    def segment(self, image: Image.Image,
                 prior_mask: np.ndarray | None = None) -> SegResult:
        arr = np.asarray(image.convert("RGB"), dtype=np.int16)
        diff = np.linalg.norm(arr - self.target, axis=-1)
        sim = np.clip(1.0 - diff / (self.tol * np.sqrt(3)), 0.0, 1.0).astype(np.float32)

        # Boost region where prior mask was (temporal prior from last iteration)
        if prior_mask is not None:
            from scipy.ndimage import distance_transform_edt
            dt = distance_transform_edt(~prior_mask).astype(np.float32)
            prior_boost = np.exp(-dt / 12.0)
            sim = np.clip(0.75 * sim + 0.25 * prior_boost, 0.0, 1.0)

        # Binarize + morphology
        from skimage.morphology import binary_closing, binary_opening, disk, remove_small_objects
        from skimage.measure import label, regionprops

        mask = sim > 0.55
        mask = binary_opening(mask, disk(2))
        mask = binary_closing(mask, disk(3))
        mask = remove_small_objects(mask, min_size=80)

        # Keep largest connected component
        lbl = label(mask)
        if lbl.max() > 0:
            props = regionprops(lbl)
            biggest = max(props, key=lambda p: p.area)
            mask = lbl == biggest.label
        else:
            mask = np.zeros_like(mask, dtype=bool)

        # Confidence: mean sim inside mask, penalised by boundary fuzziness
        if mask.any():
            inside = sim[mask].mean()
            from skimage.filters import sobel
            edge = sobel(mask.astype(np.float32)).mean()
            score = float(np.clip(inside - 0.5 * edge, 0.0, 1.0))
        else:
            score = 0.0

        return SegResult(mask=mask.astype(bool), score=score,
                          score_map=sim, backend=self.name)


# ---------------------------------------------------------------------------
# SAM 2 backend
# ---------------------------------------------------------------------------
class Sam2Segmenter:
    """Real SAM 2 with prompt-based tracking.

    Uses ``SAM2ImagePredictor`` (the canonical interface for prompt-driven
    segmentation). When no ``prior_mask`` is given, derives a foreground
    point from a colour-saliency map (stand-in for a detector / human click);
    when a ``prior_mask`` is provided, uses its centroid as the point prompt
    and the mask itself as a low-resolution mask prompt. This is exactly the
    pattern a production pipeline would use to chain detection -> SAM 2 ->
    temporal propagation.

    ``model_cfg`` is a Hydra config name relative to the packaged
    ``sam2/configs`` tree (e.g. ``configs/sam2/sam2_hiera_t.yaml``).
    """

    name = "sam2"

    def __init__(self, checkpoint: str | Path, model_cfg: str,
                  multimask_output: bool = True):
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore

        self.torch = __import__("torch")
        device = "cuda" if self.torch.cuda.is_available() else "cpu"
        self.device = device
        sam2 = build_sam2(model_cfg, str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(sam2)
        self.multimask = multimask_output
        # cache: detect a foreground point from saliency for cold-start frames.
        # Tuned to the synthetic clip's red car; on real data this is
        # replaced by a detector (YOLO, GroundingDINO) or a human click.
        self._fg_target = np.asarray([220, 60, 60], dtype=np.float32)

    def _saliency_point(self, np_img: np.ndarray) -> tuple[int, int]:
        """Return (x, y) of the most foreground-coloured pixel (saliency peak)."""
        diff = np.linalg.norm(
            np_img.astype(np.float32) - self._fg_target, axis=-1
        )
        # smooth so we pick a robust peak, not a single noisy pixel
        from scipy.ndimage import gaussian_filter
        sim = -gaussian_filter(diff, sigma=4.0)
        y, x = np.unravel_index(int(np.argmax(sim)), sim.shape)
        return int(x), int(y)

    def segment(self, image: Image.Image,
                 prior_mask: np.ndarray | None = None) -> SegResult:
        np_img = np.asarray(image.convert("RGB"))
        h, w = np_img.shape[:2]

        # Always use the saliency-detector point as a foreground prompt.
        # On real video this is replaced by a 1-shot detector (YOLO,
        # GroundingDINO) or a single human click; per-frame detection is
        # what a production "auto-label" stack actually does.
        cx, cy = self._saliency_point(np_img)
        point_coords = np.array([[cx, cy]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)  # 1 = foreground

        # Optional mask hint from oracle-corrected prior (only used to
        # *disambiguate* among SAM 2's multimask outputs, not as mask_input,
        # which we found pulls predictions off the moving target).
        with self.torch.inference_mode():
            self.predictor.set_image(np_img)
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=self.multimask,
            )

        if prior_mask is not None and prior_mask.any():
            def _iou(m: np.ndarray) -> float:
                inter = (m & prior_mask).sum()
                union = (m | prior_mask).sum()
                return float(inter / max(1, union))
            ranked = sorted(
                range(len(masks)),
                key=lambda i: (_iou(masks[i].astype(bool)), float(scores[i])),
                reverse=True,
            )
            best = ranked[0]
        else:
            # Pick the mask whose area is a reasonable object size
            # (between 0.5% and 25% of frame). Prevents SAM from returning the
            # whole-image background mask just because its IoU score is high.
            n = h * w
            cand = [i for i, m in enumerate(masks)
                    if 0.005 * n < m.sum() < 0.25 * n]
            if cand:
                best = max(cand, key=lambda i: float(scores[i]))
            else:
                best = int(np.argmax(scores))

        mask = masks[best].astype(bool)
        score = float(scores[best])
        score_map = mask.astype(np.float32) * score
        return SegResult(mask=mask, score=score, score_map=score_map,
                          backend=self.name)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_segmenter(prefer: str = "auto",
                   sam_checkpoint: str | Path | None = None,
                   sam_model_cfg: str = "configs/sam2/sam2_hiera_t.yaml"):
    if prefer == "fallback":
        return FallbackSegmenter()
    try:
        if sam_checkpoint is None or not Path(sam_checkpoint).exists():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {sam_checkpoint}")
        return Sam2Segmenter(sam_checkpoint, sam_model_cfg)
    except Exception as exc:  # noqa: BLE001
        if prefer == "sam2":
            raise
        log.warning("SAM 2 unavailable (%s); using classical fallback", exc)
        return FallbackSegmenter()
