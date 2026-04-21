"use client";

export function StatCard({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: "accent" | "good" | "warn" | "bad";
}) {
  const ring =
    accent === "good"
      ? "ring-good/30"
      : accent === "warn"
        ? "ring-warn/30"
        : accent === "bad"
          ? "ring-bad/30"
          : "ring-accent/30";
  return (
    <div className={`panel p-4 ring-1 ${ring}`}>
      <div className="text-[11px] uppercase tracking-wider text-gray-400">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {sub ? <div className="text-xs text-gray-400 mt-1">{sub}</div> : null}
    </div>
  );
}
