"use client";
import { useEffect, useState } from "react";
import { StatCard } from "@/components/StatCard";
import { ALProgressChart } from "@/components/ALProgressChart";
import { FrameStrip, MaskOverlayViewer } from "@/components/FrameStrip";
import { ReviewQueue } from "@/components/ReviewQueue";
import { AnnotatorCanvas } from "@/components/AnnotatorCanvas";
import {
  fetchFrames,
  fetchMetrics,
  fetchQueue,
  fetchSummary,
  type FrameRecord,
  type IterationMetrics,
  type QueueItem,
  type Summary,
} from "@/lib/data";

export default function Page() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [metrics, setMetrics] = useState<IterationMetrics[]>([]);
  const [frames, setFrames] = useState<FrameRecord[]>([]);
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [iteration, setIteration] = useState(0);
  const [selected, setSelected] = useState<FrameRecord | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchSummary(), fetchMetrics(), fetchFrames(), fetchQueue()])
      .then(([s, m, f, q]) => {
        setSummary(s);
        setMetrics(m);
        setFrames(f);
        setQueue(q);
        setIteration(Math.max(0, m.length - 1));
      })
      .catch((e) => setErr(String(e)));
  }, []);

  if (err) return <main className="p-10 text-bad">{err}</main>;
  if (!summary || metrics.length === 0) return <main className="p-10 text-gray-400">Loading…</main>;

  const m = metrics[iteration];

  return (
    <main className="max-w-7xl mx-auto p-6 space-y-6">
      <header className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="text-xs uppercase tracking-widest text-accent">
            Project · Auto-labeling + Active Learning
          </div>
          <h1 className="text-3xl font-semibold mt-1">Video Active-Learning Loop</h1>
          <p className="text-gray-400 mt-1 max-w-2xl text-sm">
            SAM 2 auto-segments every frame · model uncertainty routes low-confidence frames into a
            human-review queue · corrected masks feed back as temporal priors to tighten the next pass.
          </p>
        </div>
        <div className="flex gap-2 text-xs">
          <span className="tag">source: {summary.source}</span>
          <span className="tag">backend: {summary.segmenter_backend}</span>
          <span className="tag">{summary.n_frames} frames · {summary.n_iterations} iters</span>
        </div>
      </header>

      <section className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard
          label="Auto-accept rate"
          value={`${Math.round(summary.auto_accept_first * 100)}% → ${Math.round(summary.auto_accept_last * 100)}%`}
          sub="frames that skipped human review"
          accent="accent"
        />
        <StatCard
          label="Queue depth"
          value={`${summary.queue_depth_first} → ${summary.queue_depth_last}`}
          sub="pending review at iteration end"
          accent="warn"
        />
        <StatCard
          label="Mean IoU vs oracle"
          value={`${summary.mean_iou_first.toFixed(2)} → ${summary.mean_iou_last.toFixed(2)}`}
          sub="mask quality across the clip"
          accent="good"
        />
        <StatCard
          label="Corrections applied"
          value={String(metrics.reduce((a, b) => a + b.corrections_applied, 0))}
          sub="oracle edits fed back into the loop"
        />
      </section>

      <ALProgressChart metrics={metrics} />

      <section className="panel p-3 flex flex-wrap items-center gap-2">
        <span className="text-xs text-gray-400 mr-2">Iteration</span>
        {metrics.map((it) => (
          <button
            key={it.iteration}
            onClick={() => setIteration(it.iteration)}
            className={`tag ${iteration === it.iteration ? "border-accent text-accent" : ""}`}
          >
            it {it.iteration} · τ={it.threshold.toFixed(2)} · q={it.n_queued}
          </button>
        ))}
      </section>

      <FrameStrip frames={frames} iteration={iteration} onSelect={setSelected} selected={selected} />

      <section className="grid md:grid-cols-2 gap-4">
        <MaskOverlayViewer frame={selected} iteration={iteration} />
        <AnnotatorCanvas frame={selected} />
      </section>

      <ReviewQueue items={queue} frames={frames} onSelect={setSelected} />

      <footer className="text-xs text-gray-500 pt-6 border-t border-line mt-6">
        Built with Next.js 14 · SAM 2 (classical fallback) · FastAPI · scikit-image. Precomputed run
        baked into <span className="mono">/public/data</span>. In production, the review queue is a
        Redis/Celery pipeline fronted by FastAPI; the UI contract is identical.
      </footer>
    </main>
  );
}
