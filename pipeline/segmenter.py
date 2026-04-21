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
    """Segments the most salient foreground blob via colour & gradient.

    Tuned to produce slightly *wrong* masks on hard frames (fog, dusk,
    occlusion) so the uncertainty signal is meaningful.
    """

    name = "classical"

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
    """Real SAM 2 auto-mask generator. Only loads if the ``sam2`` package and
    a checkpoint are present."""

    name = "sam2"

    def __init__(self, checkpoint: str | Path, model_cfg: str):
        import torch  # noqa: F401
        from sam2.build_sam import build_sam2  # type: ignore
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore

        self.torch = __import__("torch")
        device = "cuda" if self.torch.cuda.is_available() else "cpu"
        sam2 = build_sam2(model_cfg, checkpoint, device=device)
        self.gen = SAM2AutomaticMaskGenerator(sam2)

    def segment(self, image: Image.Image,
                 prior_mask: np.ndarray | None = None) -> SegResult:
        np_img = np.asarray(image.convert("RGB"))
        anns = self.gen.generate(np_img)
        if not anns:
            h, w = np_img.shape[:2]
            return SegResult(mask=np.zeros((h, w), bool), score=0.0,
                              score_map=np.zeros((h, w), np.float32),
                              backend=self.name)
        # Pick mask closest to prior, else largest
        if prior_mask is not None and prior_mask.any():
            def iou(m: np.ndarray) -> float:
                inter = (m & prior_mask).sum()
                union = (m | prior_mask).sum()
                return float(inter / max(1, union))
            pick = max(anns, key=lambda a: iou(a["segmentation"]))
        else:
            pick = max(anns, key=lambda a: a.get("predicted_iou", 0.0) * a["area"])
        mask = pick["segmentation"].astype(bool)
        score = float(pick.get("predicted_iou", pick.get("stability_score", 0.5)))
        score_map = mask.astype(np.float32) * score
        return SegResult(mask=mask, score=score, score_map=score_map,
                          backend=self.name)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def get_segmenter(prefer: str = "auto",
                   sam_checkpoint: str | Path | None = None,
                   sam_model_cfg: str = "sam2_hiera_t.yaml"):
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
