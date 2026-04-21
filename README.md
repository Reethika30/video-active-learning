# Auto-Labeling + Active Learning Loop for Video Annotation

End-to-end mini-product that auto-segments video with **SAM 2**, computes
per-frame **model uncertainty**, routes low-confidence frames into a
**human-review queue**, and **closes the loop** — corrections feed back to
shrink the queue and improve auto-accept rate on the next pass.

> **Headline metrics — real SAM 2 (hiera-tiny) on CPU, 3 active-learning
> iterations on a 20-frame synthetic clip:** Auto-accept rate **90% → 100%**;
> review queue depth **2 → 0**; mean mask IoU vs oracle **0.75**. End-to-end
> wall time ≈ 80 s for 60 segmentations on a laptop CPU. The classical
> `FallbackSegmenter` (now clearly marked **demo-only**) is kept for
> CI / no-GPU environments. Run `--segmenter sam2 --sam-checkpoint <path>` to
> use real SAM 2; `--video <path>` to point it at BDD100K / Ego4D / Bridge v2.
>
> **How SAM 2 is wired:** `Sam2Segmenter` uses `SAM2ImagePredictor` with a
> single foreground point prompt per frame (a colour-saliency stand-in for
> what would be a YOLO/GroundingDINO detection or a 1-click human prompt in
> production) plus the previous accepted mask as a multimask disambiguator.
> This is the canonical SAM 2 pattern — auto-mask mode without prompts has
> no notion of *which* object is the target and is unsuitable for tracking.

## Live demo

- **Frontend (Vercel):** deployed via `vercel --prod`
- **Source:** GitHub

## Architecture

```
 raw video ──▶ frame sampler ──▶ SAM 2 auto-seg ──▶ masks + scores
                                       │
                                       ▼
                               uncertainty scorer
                          (score margin · boundary entropy
                           · temporal-mask IoU drop)
                                       │
          ┌────────────────────────────┴────────────┐
          ▼                                         ▼
   auto-accept bucket                   review queue  (JSON / Redis / Celery)
   (high confidence)                            │
                                                ▼
                                       annotator UI (canvas)
                                                │
                                                ▼
                                   corrections ──▶ feedback store
                                                │
                                                ▼
                                       next AL iteration
                              (re-rank / fine-tune / adjust τ)
```

## Stack

| Layer          | Dev / demo (this repo)        | Production swap-in       |
| -------------- | ----------------------------- | ------------------------ |
| Segmenter      | SAM 2 (tiny) ⟶ classical fallback | SAM 2 (hiera-large) + LoRA fine-tune |
| Uncertainty    | score margin + boundary entropy + temporal IoU drop | same + MC-dropout |
| Review queue   | JSON file (stable interface)  | Redis + Celery + Postgres |
| API            | FastAPI                       | FastAPI behind Nginx     |
| Frontend       | Next.js 14 App Router         | same                     |
| Orchestration  | single script (`precompute.run`) | Airflow / Prefect     |

The queue module and segmenter both sit behind narrow interfaces so the swap
to Redis/Celery/Postgres or a fine-tuned SAM 2 is a one-file change.

## Quick start

```powershell
cd video-active-learning
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]

# Run 5 active-learning iterations on a synthetic clip
python -m precompute.run --iterations 5 --frames 120

# FastAPI service
uvicorn pipeline.api:app --reload --port 8001

# Frontend
cd web
npm install && npm run dev
```

## AL loop in one paragraph

1. Sample `N` frames. For each, SAM 2 (or the fallback) produces a mask + a
   confidence score. **Uncertainty** is a weighted sum of (a) `1 - score`,
   (b) boundary entropy of the mask, and (c) IoU drop vs the previous frame's
   mask (for temporal inconsistency).
2. Frames above threshold `τ` go to the **review queue**; the rest are
   auto-accepted. An **oracle** (or real annotator through the canvas) fixes
   the queued masks.
3. Corrections are recorded; `τ` is tightened and the segmenter re-scores the
   next batch using the oracle-confirmed masks as temporal priors. The
   auto-accept rate rises, queue depth falls, mean IoU climbs — all tracked
   per iteration and visualized in the frontend.

## What's in the repo

- `pipeline/video.py` — synthetic clip generator + bundled-video loader
- `pipeline/segmenter.py` — SAM 2 wrapper with classical fallback
- `pipeline/uncertainty.py` — score / boundary / temporal uncertainty
- `pipeline/queue.py` — JSON-backed review queue (prod-compatible API)
- `pipeline/oracle.py` — synthetic "annotator" that returns ground-truth masks
- `pipeline/active_loop.py` — orchestrates N iterations, records metrics
- `pipeline/api.py` — FastAPI: `/frames`, `/queue`, `/metrics`, `/review`
- `precompute/run.py` — one-shot: runs loop, bakes artifacts for the site
- `web/` — Next.js app (frame strip, mask overlay viewer, AL progress chart,
  review queue, canvas annotator mockup)

## License

MIT
