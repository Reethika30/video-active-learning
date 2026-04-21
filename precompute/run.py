"""Precompute: run the active-learning loop, bake everything the web app
needs into ``web/public/{data,thumbs,masks}``."""
from __future__ import annotations

import argparse
import io
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.active_loop import FrameRecord, IterationMetrics, run_loop
from pipeline.oracle import Oracle
from pipeline.queue import ReviewQueue
from pipeline.segmenter import get_segmenter
from pipeline.video import synthetic_clip, video_frames

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB = REPO_ROOT / "web" / "public"
DATA = WEB / "data"
THUMBS = WEB / "thumbs"
MASKS = WEB / "masks"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s :: %(message)s")
log = logging.getLogger("precompute")


def _save_jpeg(img: Image.Image, dst: Path, size: int = 192, quality: int = 78) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = img.copy()
    im.thumbnail((size, size))
    im.save(dst, format="JPEG", quality=quality, optimize=True)
    return f"/{dst.relative_to(WEB).as_posix()}"


def _save_mask_png(mask: np.ndarray, color: tuple[int, int, int], dst: Path,
                    size: int = 192, alpha: int = 170) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask, 0] = color[0]
    rgba[mask, 1] = color[1]
    rgba[mask, 2] = color[2]
    rgba[mask, 3] = alpha
    im = Image.fromarray(rgba, mode="RGBA")
    im.thumbnail((size, size))
    im.save(dst, format="PNG", optimize=True)
    return f"/{dst.relative_to(WEB).as_posix()}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=str, default=None,
                   help="Path to a real video (mp4/mkv/...). If omitted, uses a synthetic clip.")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--initial-tau", type=float, default=0.22)
    p.add_argument("--sam-checkpoint", type=str, default=None)
    p.add_argument("--sam-config", type=str,
                   default="configs/sam2/sam2_hiera_t.yaml")
    p.add_argument("--segmenter", choices=["auto", "sam2", "fallback"], default="auto")
    args = p.parse_args()

    for d in (DATA, THUMBS, MASKS):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Frames
    if args.video:
        log.info("Loading frames from %s", args.video)
        frames = list(video_frames(args.video, max_frames=args.frames))
    else:
        log.info("Generating synthetic clip (%d frames)", args.frames)
        frames = synthetic_clip(n_frames=args.frames)

    # 2. Segmenter + oracle + queue
    segmenter = get_segmenter(prefer=args.segmenter,
                               sam_checkpoint=args.sam_checkpoint,
                               sam_model_cfg=args.sam_config)
    log.info("Segmenter backend: %s", segmenter.__class__.__name__)
    oracle = Oracle()
    queue_path = DATA / "queue.json"
    if queue_path.exists():
        queue_path.unlink()  # fresh run
    queue = ReviewQueue(queue_path)

    # 3. Bake thumbnails & GT masks upfront
    log.info("Baking frame thumbnails ...")
    for f in frames:
        _save_jpeg(f.image, THUMBS / f"{f.frame_id}.jpg")
        if f.gt_mask is not None:
            _save_mask_png(f.gt_mask, (60, 220, 120),
                            MASKS / f"{f.frame_id}.gt.png")

    # 4. Run AL loop, save masks from the final iteration
    final_results = None

    def on_iter(it: int, m: IterationMetrics, results):
        nonlocal final_results
        final_results = results
        log.info("  iter=%d queued=%d auto=%d mIoU=%.3f", it, m.n_queued,
                 m.n_auto_accepted, m.mean_iou_vs_oracle)

    metrics, final_results = run_loop(
        frames=frames,
        segmenter=segmenter,
        oracle=oracle,
        queue=queue,
        iterations=args.iterations,
        initial_threshold=args.initial_tau,
        on_iteration=on_iter,
    )

    log.info("Saving final-iteration predicted masks ...")
    for f, r in zip(frames, final_results):
        _save_mask_png(r.mask, (244, 114, 182),
                        MASKS / f"{f.frame_id}.pred.png")

    # 5. Bake frame records & summary
    frame_records = []
    for f in frames:
        rec = FrameRecord(
            frame_id=f.frame_id,
            index=f.index,
            thumb=f"/thumbs/{f.frame_id}.jpg",
            pred_mask_png=f"/masks/{f.frame_id}.pred.png",
            gt_mask_png=f"/masks/{f.frame_id}.gt.png" if f.gt_mask is not None else None,
        )
        # stitch per-iteration history for this frame
        for m in metrics:
            u = m.uncertainty_values[f.index] if f.index < len(m.uncertainty_values) else 0.0
            rec.uncertainty_history.append(round(u, 4))
            status = "queued" if u > m.threshold else "auto"
            rec.status_history.append(status)
        frame_records.append(rec)

    (DATA / "frames.json").write_text(
        json.dumps([asdict(r) for r in frame_records]), encoding="utf-8"
    )
    (DATA / "metrics.json").write_text(
        json.dumps([asdict(m) for m in metrics]), encoding="utf-8"
    )

    # Summary card
    first = metrics[0]
    last = metrics[-1]
    summary = {
        "source": args.video or "synthetic",
        "segmenter_backend": segmenter.name,
        "n_frames": len(frames),
        "n_iterations": len(metrics),
        "auto_accept_first": round(first.auto_accept_rate, 3),
        "auto_accept_last": round(last.auto_accept_rate, 3),
        "queue_depth_first": first.n_queued,
        "queue_depth_last": last.n_queued,
        "mean_iou_first": round(first.mean_iou_vs_oracle, 3),
        "mean_iou_last": round(last.mean_iou_vs_oracle, 3),
        "headline": (
            f"Auto-accept {round(first.auto_accept_rate*100)}% → "
            f"{round(last.auto_accept_rate*100)}% · "
            f"queue {first.n_queued} → {last.n_queued} · "
            f"mIoU {first.mean_iou_vs_oracle:.2f} → {last.mean_iou_vs_oracle:.2f} "
            f"across {len(metrics)} iterations on {len(frames)} frames"
        ),
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log.info("\n%s", json.dumps(summary, indent=2))
    log.info("Artifacts written under %s", WEB)


if __name__ == "__main__":
    main()
