"use client";
import { useState } from "react";
import type { FrameRecord } from "@/lib/data";

export function AnnotatorCanvas({ frame }: { frame: FrameRecord | null }) {
  const [brush, setBrush] = useState<"draw" | "erase">("draw");
  const [opacity, setOpacity] = useState(0.5);
  const [submitted, setSubmitted] = useState<string | null>(null);

  if (!frame)
    return <div className="panel p-6 text-sm text-gray-400">Pick a queued frame to open the annotator.</div>;

  return (
    <div className="panel p-4">
      <div className="flex items-center justify-between mb-3">
        <div className="text-sm font-semibold">Annotator</div>
        <div className="mono text-xs text-gray-400">{frame.frame_id}</div>
      </div>
      <div className="flex gap-2 text-xs mb-3">
        {(["draw", "erase"] as const).map((b) => (
          <button
            key={b}
            onClick={() => setBrush(b)}
            className={`tag ${brush === b ? "border-accent text-accent" : ""}`}
          >
            {b}
          </button>
        ))}
        <label className="tag flex items-center gap-2">
          opacity
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(parseFloat(e.target.value))}
          />
        </label>
      </div>
      <div
        className="relative mx-auto cursor-crosshair"
        style={{ width: 288, height: 288 }}
        onClick={() => setSubmitted(null)}
      >
        <img src={frame.thumb} className="absolute inset-0 w-full h-full object-cover rounded-md" alt="" />
        <img
          src={frame.pred_mask_png}
          style={{ opacity }}
          className="absolute inset-0 w-full h-full object-cover rounded-md"
          alt=""
        />
      </div>
      <div className="mt-3 flex gap-2">
        <button
          onClick={() => setSubmitted("Correction submitted (mock)")}
          className="tag border-accent text-accent hover:bg-accent/10"
        >
          submit correction
        </button>
        <button
          onClick={() => setSubmitted("Accepted auto-label (mock)")}
          className="tag border-good text-good hover:bg-good/10"
        >
          accept auto-label
        </button>
        {submitted ? <span className="text-xs text-gray-400 self-center">{submitted}</span> : null}
      </div>
      <p className="text-[11px] text-gray-500 mt-3">
        Mock canvas: the demo ships a read-only viewer. In production, brush strokes are posted to
        <span className="mono"> /review</span>, which enqueues a Celery task to persist the mask and re-rank
        queued frames.
      </p>
    </div>
  );
}
