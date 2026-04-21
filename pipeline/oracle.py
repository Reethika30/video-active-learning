"""Synthetic annotator ('oracle').

For the demo we know the ground-truth mask because frames are generated with
one. The oracle returns it, optionally adding a small human-like error so the
loop's IoU ceiling is realistic rather than a perfect 1.0.
"""
from __future__ import annotations

import numpy as np


class Oracle:
    def __init__(self, noise_pixels: int = 2, seed: int = 42):
        self.noise_pixels = noise_pixels
        self.rng = np.random.default_rng(seed)

    def correct(self, gt_mask: np.ndarray) -> np.ndarray:
        """Return an approximately-ground-truth mask with human-like wobble."""
        from scipy.ndimage import binary_dilation, binary_erosion

        m = gt_mask.copy()
        # random pixel-perfect jitter on the boundary
        if self.noise_pixels > 0:
            k = int(self.rng.integers(0, self.noise_pixels + 1))
            if k > 0:
                if self.rng.random() < 0.5:
                    m = binary_dilation(m, iterations=k)
                else:
                    m = binary_erosion(m, iterations=k)
        return m.astype(bool)
