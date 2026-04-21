"use client";
import { useState } from "react";
import type { FrameRecord, IterationMetrics } from "@/lib/data";

export function FrameStrip({
  frames,
  iteration,
  onSelect,
  selected,
}: {
  frames: FrameRecord[];
  iteration: number;
  onSelect: (f: FrameRecord) => void;
  selected: FrameRecord | null;
}) {
  return (
    <div className="panel p-3">
      <div className="text-xs text-gray-400 mb-2">
        {frames.length} frames · iter {iteration} · click a frame
      </div>
      <div className="flex gap-1 overflow-x-auto pb-2">
        {frames.map((f) => {
          const u = f.uncertainty_history[iteration] ?? 0;
          const status = f.status_history[iteration] ?? "auto";
          const ring =
            status === "queued" ? "ring-2 ring-bad" : "ring-1 ring-line";
          const isSelected = selected?.frame_id === f.frame_id;
          return (
            <button
              key={f.frame_id}
              onClick={() => onSelect(f)}
              className={`relative shrink-0 ${ring} ${isSelected ? "outline outline-2 outline-accent" : ""} rounded-md overflow-hidden`}
              title={`${f.frame_id} · u=${u.toFixed(2)} · ${status}`}
            >
              <img src={f.thumb} className="h-16 w-16 object-cover" alt={f.frame_id} />
              <span
                className="absolute bottom-0 left-0 h-0.5 bg-accent"
                style={{ width: `${Math.min(100, u * 100)}%` }}
              />
            </button>
          );
        })}
      </div>
    </div>
  );
}

export function MaskOverlayViewer({ frame, iteration }: { frame: FrameRecord | null; iteration: number }) {
  const [showGT, setShowGT] = useState(true);
  const [showPred, setShowPred] = useState(true);
  if (!frame)
    return (
      <div className="panel p-6 text-sm text-gray-400">Select a frame above to inspect its masks.</div>
    );
  const u = frame.uncertainty_history[iteration] ?? 0;
  const s = frame.status_history[iteration] ?? "auto";
  return (
    <div className="panel p-4">
      <div className="flex items-center justify-between mb-2">
        <div className="text-sm mono">{frame.frame_id}</div>
        <div className="flex gap-2 text-xs">
          <span className={`tag ${s === "queued" ? "border-bad text-bad" : "border-good text-good"}`}>
            {s}
          </span>
          <span className="tag">u={u.toFixed(2)}</span>
        </div>
      </div>
      <div className="relative mx-auto" style={{ width: 256, height: 256 }}>
        <img src={frame.thumb} className="absolute inset-0 w-full h-full object-cover rounded-md" alt="" />
        {showGT && frame.gt_mask_png ? (
          <img src={frame.gt_mask_png} className="absolute inset-0 w-full h-full object-cover rounded-md" alt="" />
        ) : null}
        {showPred ? (
          <img src={frame.pred_mask_png} className="absolute inset-0 w-full h-full object-cover rounded-md" alt="" />
        ) : null}
      </div>
      <div className="flex gap-3 mt-3 text-xs">
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={showPred} onChange={(e) => setShowPred(e.target.checked)} />
          <span className="text-accent2">predicted</span>
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={showGT} onChange={(e) => setShowGT(e.target.checked)} />
          <span className="text-good">oracle / ground-truth</span>
        </label>
      </div>
    </div>
  );
}
