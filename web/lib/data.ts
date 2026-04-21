export type Summary = {
  source: string;
  segmenter_backend: string;
  n_frames: number;
  n_iterations: number;
  auto_accept_first: number;
  auto_accept_last: number;
  queue_depth_first: number;
  queue_depth_last: number;
  mean_iou_first: number;
  mean_iou_last: number;
  headline: string;
};

export type IterationMetrics = {
  iteration: number;
  threshold: number;
  n_frames: number;
  n_queued: number;
  n_auto_accepted: number;
  auto_accept_rate: number;
  mean_iou_vs_oracle: number;
  mean_uncertainty: number;
  corrections_applied: number;
  uncertainty_values: number[];
};

export type FrameRecord = {
  frame_id: string;
  index: number;
  thumb: string;
  pred_mask_png: string;
  gt_mask_png: string | null;
  uncertainty_history: number[];
  iou_history: number[];
  status_history: string[];
};

export type QueueItem = {
  frame_id: string;
  iteration: number;
  uncertainty: number;
  reason: string;
  assigned_to: string | null;
  status: string;
  history: { event: string; iteration: number; reason?: string }[];
};

async function load<T>(name: string): Promise<T> {
  const res = await fetch(`/data/${name}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`failed to load ${name}`);
  return (await res.json()) as T;
}

export const fetchSummary = () => load<Summary>("summary.json");
export const fetchMetrics = () => load<IterationMetrics[]>("metrics.json");
export const fetchFrames = () => load<FrameRecord[]>("frames.json");
export const fetchQueue = () => load<QueueItem[]>("queue.json");
