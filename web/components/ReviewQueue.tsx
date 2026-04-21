"use client";
import type { FrameRecord, QueueItem } from "@/lib/data";

export function ReviewQueue({
  items,
  frames,
  onSelect,
}: {
  items: QueueItem[];
  frames: FrameRecord[];
  onSelect: (f: FrameRecord) => void;
}) {
  const idx = new Map(frames.map((f) => [f.frame_id, f]));
  const sorted = [...items].sort((a, b) => b.uncertainty - a.uncertainty);
  const pending = sorted.filter((i) => i.status === "pending" || i.status === "reviewing");
  const done = sorted.filter((i) => i.status === "corrected");

  return (
    <div className="panel p-4">
      <div className="flex items-center justify-between mb-3">
        <div className="text-sm font-semibold">Human review queue</div>
        <div className="text-xs text-gray-400">
          {pending.length} pending · {done.length} corrected
        </div>
      </div>
      <div className="grid grid-cols-3 md:grid-cols-6 gap-2 max-h-[420px] overflow-y-auto">
        {sorted.slice(0, 48).map((it) => {
          const f = idx.get(it.frame_id);
          if (!f) return null;
          const tone =
            it.status === "corrected"
              ? "border-good/50"
              : it.status === "auto_accepted"
                ? "border-gray-700"
                : "border-bad/70";
          return (
            <button
              key={it.frame_id}
              onClick={() => onSelect(f)}
              className={`panel p-2 text-left border ${tone} hover:outline hover:outline-accent`}
            >
              <div className="relative h-16 w-full">
                <img src={f.thumb} className="absolute inset-0 w-full h-full object-cover rounded" alt="" />
                <img src={f.pred_mask_png} className="absolute inset-0 w-full h-full object-cover rounded" alt="" />
              </div>
              <div className="mt-2 text-[11px] mono">{it.frame_id}</div>
              <div className="text-[11px] text-gray-400">
                u={it.uncertainty.toFixed(2)} · it {it.iteration}
              </div>
              <div className="text-[10px] text-gray-500">{it.status}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
