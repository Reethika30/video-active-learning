"use client";
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, CartesianGrid } from "recharts";
import type { IterationMetrics } from "@/lib/data";

export function ALProgressChart({ metrics }: { metrics: IterationMetrics[] }) {
  const data = metrics.map((m) => ({
    iter: `it ${m.iteration}`,
    "auto-accept %": Math.round(m.auto_accept_rate * 100),
    "queue depth": m.n_queued,
    "mean IoU (×100)": Math.round(m.mean_iou_vs_oracle * 100),
  }));
  return (
    <div className="panel p-4 h-[280px]">
      <div className="text-sm text-gray-300 mb-2">Active-learning progress</div>
      <ResponsiveContainer width="100%" height="88%">
        <LineChart data={data}>
          <CartesianGrid stroke="#1f2937" strokeDasharray="3 3" />
          <XAxis dataKey="iter" stroke="#9ca3af" fontSize={12} />
          <YAxis stroke="#9ca3af" fontSize={12} />
          <Tooltip contentStyle={{ background: "#0b0f17", border: "1px solid #1f2937" }} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Line type="monotone" dataKey="auto-accept %" stroke="#a855f7" strokeWidth={2} dot />
          <Line type="monotone" dataKey="queue depth" stroke="#f472b6" strokeWidth={2} dot />
          <Line type="monotone" dataKey="mean IoU (×100)" stroke="#4ade80" strokeWidth={2} dot />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
