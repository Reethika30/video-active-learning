"""Frame source.

Two paths:

* ``synthetic_clip`` — deterministic driving/robotics-looking clip where a
  foreground object (a car) moves across a varied background, with occasional
  occlusions. Produces *ground-truth* masks as a side effect so the oracle has
  something to return in the active-learning loop.

* ``video_frames`` — sample frames from any video file (BDD100K, Ego4D,
  Bridge v2, phone clip, …) using ``imageio`` if installed, else bails
  gracefully with a clear error.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass
class Frame:
    frame_id: str
    index: int
    timestamp_s: float
    image: Image.Image                 # RGB, uint8
    gt_mask: np.ndarray | None = None  # bool, shape (H, W); None for real video


# ---------------------------------------------------------------------------
# Synthetic clip
# ---------------------------------------------------------------------------
def _bg(seed: int, size: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    # layered gradients so DINO/SAM have texture to latch onto
    y = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    r = (0.2 + 0.6 * y + 0.1 * np.sin(6 * x + seed))
    g = (0.3 + 0.4 * (1 - y) + 0.1 * np.cos(4 * x + seed * 0.7))
    b = (0.5 + 0.3 * y + 0.1 * np.sin(3 * x + seed * 1.3))
    img = np.stack([r, g, b], axis=-1)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    # buildings
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for _ in range(rng.integers(3, 8)):
        bx = int(rng.integers(0, size))
        bw = int(rng.integers(20, 80))
        bh = int(rng.integers(30, 100))
        c = (int(rng.integers(40, 140)),) * 3
        d.rectangle([bx, size // 2 - bh, bx + bw, size // 2], fill=c)
    # road
    d.polygon([(size * 0.25, size // 2), (size * 0.75, size // 2),
               (size, size), (0, size)], fill=(45, 45, 55))
    # noise
    arr = np.asarray(pil, dtype=np.int16)
    arr += rng.integers(-8, 9, arr.shape, dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _draw_car(img: Image.Image, cx: int, cy: int, w: int, h: int,
               color=(220, 60, 60), seed: int = 0) -> np.ndarray:
    """Draw a car and return its ground-truth mask."""
    size = img.size[0]
    mask = np.zeros((size, size), dtype=bool)
    d = ImageDraw.Draw(img)
    # body
    body_box = [cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2]
    d.rounded_rectangle(body_box, radius=max(2, h // 6), fill=color, outline=(20, 20, 20))
    # cabin
    cabin = [cx - w // 3, cy - h, cx + w // 3, cy - h // 2]
    d.rounded_rectangle(cabin, radius=max(2, h // 8),
                        fill=(180, 220, 255), outline=(20, 20, 20))
    # wheels
    r = max(2, h // 4)
    d.ellipse([cx - w // 2 + 2, cy + h // 2 - r, cx - w // 2 + 2 + 2 * r, cy + h // 2 + r],
              fill=(20, 20, 20))
    d.ellipse([cx + w // 2 - 2 - 2 * r, cy + h // 2 - r, cx + w // 2 - 2, cy + h // 2 + r],
              fill=(20, 20, 20))
    # fill mask (rectangle union for body + cabin + wheels approx)
    x0, y0, x1, y1 = body_box
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(size - 1, x1), min(size - 1, y1)
    mask[y0:y1, x0:x1] = True
    cx0, cy0, cx1, cy1 = cabin
    cx0, cy0, cx1, cy1 = max(0, cx0), max(0, cy0), min(size - 1, cx1), min(size - 1, cy1)
    mask[cy0:cy1, cx0:cx1] = True
    return mask


def synthetic_clip(n_frames: int = 120, size: int = 256,
                    seed: int = 7) -> list[Frame]:
    """Deterministic synthetic clip: a red car crosses left→right with some
    occlusion events. Returns frames with ground-truth masks."""
    rng = np.random.default_rng(seed)
    frames: list[Frame] = []
    for i in range(n_frames):
        bg = _bg(seed + i // 30, size).copy()  # background shifts every ~30 frames
        # car trajectory
        t = i / max(1, n_frames - 1)
        cx = int(40 + t * (size - 80))
        cy = int(size * 0.62 + 6 * np.sin(i * 0.15))
        w = 60 + int(10 * np.sin(i * 0.1))
        h = 24 + int(4 * np.cos(i * 0.1))
        mask = _draw_car(bg, cx, cy, w, h,
                          color=(220, 60, 60), seed=i)

        # occasional occlusion: a pole or pedestrian in front of the car
        if i % 23 == 0:
            d = ImageDraw.Draw(bg)
            d.rectangle([cx - 4, cy - h, cx + 4, cy + h],
                        fill=(40, 40, 40))

        # global weather variation on some frames (hurts the segmenter)
        if 40 <= i < 55:
            bg = bg.filter(ImageFilter.GaussianBlur(radius=1.4))  # fog
        if 75 <= i < 90:
            arr = np.asarray(bg, dtype=np.int16)
            arr = np.clip(arr * 0.55, 0, 255).astype(np.uint8)  # dusk
            bg = Image.fromarray(arr)

        frame_id = hashlib.md5(f"syn-{i}-{seed}".encode()).hexdigest()[:10]
        frames.append(Frame(frame_id=frame_id, index=i,
                             timestamp_s=i / 10.0, image=bg, gt_mask=mask))
    return frames


# ---------------------------------------------------------------------------
# Real video loader
# ---------------------------------------------------------------------------
def video_frames(path: str | Path, stride: int = 5,
                  max_frames: int | None = 200, size: int = 256) -> Iterator[Frame]:
    import imageio.v3 as iio  # type: ignore

    n = 0
    for i, rgb in enumerate(iio.imiter(str(path))):
        if i % stride != 0:
            continue
        img = Image.fromarray(rgb).convert("RGB").resize((size, size))
        frame_id = hashlib.md5(f"{path}-{i}".encode()).hexdigest()[:10]
        yield Frame(frame_id=frame_id, index=n, timestamp_s=i / 30.0,
                     image=img, gt_mask=None)
        n += 1
        if max_frames is not None and n >= max_frames:
            break


def image_to_jpeg_bytes(img: Image.Image, quality: int = 78) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()
