// Types mirror the JSON from src/agenteval/web/server.py.

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };

export interface EvaluatorSummary {
  name: string;
  version: string;
  n: number;
  passed: number;
  failed: number;
  errored: number;
  pass_rate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  mean_score: number | null;
}

export interface Summary {
  n_runs: number;
  n_tasks: number;
  n_agent_errors: number;
  passed: number;
  pass_rate: number | null;
  ci_low: number | null;
  ci_high: number | null;
  evaluators: EvaluatorSummary[];
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  total_cost_usd: number | null;
  total_input_tokens: number | null;
  total_output_tokens: number | null;
  judge_cost_usd: number | null;
}

export interface ExperimentHead {
  id: string;
  name: string;
  created_at: string;
  suite_name: string | null;
  suite_version: string | null;
  suite_hash: string | null;
  git_sha: string | null;
  config: { [key: string]: Json };
  summary: Summary;
}

export interface Score {
  evaluator: string;
  evaluator_version: string;
  score: number | null;
  passed: boolean | null;
  reason: string | null;
  judge_model: string | null;
  details: { [key: string]: Json };
  errored: boolean;
}

export interface TaskResult {
  task_id: string;
  repeat: number;
  run_id: string;
  status: "ok" | "error" | "running";
  output: Json;
  input: Json;
  error: string | null;
  latency_ms: number | null;
  cost_usd: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  scores: Score[];
  passed: boolean;
}

export interface ExperimentDetail extends ExperimentHead {
  previous_id: string | null;
  judges: string[];
  results: TaskResult[];
}

export interface SpanEvent {
  name: string;
  timestamp: string;
  attributes: { [key: string]: Json };
}

export interface Span {
  span_id: string;
  parent_id: string | null;
  run_id: string;
  seq: number;
  name: string;
  kind: "llm" | "tool" | "agent_step" | "retriever" | "chain";
  status: "ok" | "error";
  started_at: string;
  ended_at: string | null;
  latency_ms: number | null;
  input: Json;
  output: Json;
  error: string | null;
  model: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  attributes: { [key: string]: Json };
  events: SpanEvent[];
}

export interface SpanNode {
  span: Span;
  children: SpanNode[];
}

export interface RunRecord {
  run_id: string;
  name: string | null;
  experiment_id: string | null;
  task_id: string | null;
  replay_of: string | null;
  replay_mode: string | null;
  status: "ok" | "error" | "running";
  started_at: string;
  ended_at: string | null;
  latency_ms: number | null;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  error: string | null;
  metadata: { [key: string]: Json };
}

export interface RunDetail {
  run: RunRecord;
  roots: SpanNode[];
  scores: Score[];
  expected: Json;
}

export interface Metric {
  name: string;
  kind: "quality" | "budget";
  direction: string;
  baseline: number;
  candidate: number;
  diff: number;
  ci_low: number;
  ci_high: number;
  p_value: number;
  p_adjusted: number;
  diff_count: number;
  relative_change: number | null;
  verdict: "improved" | "regressed" | "no significant change";
}

export interface TaskChange {
  task_id: string;
  baseline: number;
  candidate: number;
  baseline_run: string;
  candidate_run: string;
  reason: string | null;
}

export interface Comparison {
  baseline: ExperimentHead;
  candidate: ExperimentHead;
  n_paired: number;
  metrics: Metric[];
  regressions: TaskChange[];
  fixes: TaskChange[];
  warnings: string[];
  gate: { passed: boolean; failures: string[] };
}

export interface LabelItem {
  run_id: string;
  task_id: string;
  repeat: number;
  input: Json;
  expected: Json;
  output: Json;
  error: string | null;
  label: string | null;
  note: string | null;
}

export interface Labeling {
  experiment_id: string;
  name: string;
  rubric: string;
  rubric_text: string | null;
  scale: [number, number] | null;
  items: LabelItem[];
}

export interface Calibration {
  experiment_id: string;
  experiment_name: string;
  rubric: string;
  scale: [number, number] | null;
  n: number;
  agreement: number | null;
  kappa: number | null;
  kappa_ci: [number, number] | null;
  weighted: boolean;
  interpretation: string;
  human_kappa: number | null;
  human_pairs: number;
  labelers: string[];
  unlabeled_runs: number;
  categories: (string | number)[];
  confusion: { human: string | number; judge: string | number; count: number }[];
  disagreements: {
    task_id: string;
    run_id: string;
    labeler: string;
    human: string | number;
    judge: string | number;
    judge_reason: string | null;
    note: string | null;
  }[];
  warnings: string[];
}

export interface Overview {
  experiments: number;
  runs: number;
  datasets: number;
  tasks: number;
  cost_usd: number;
}

export interface DatasetVersion {
  name: string;
  version: string;
  suite_id: string;
  suite_hash: string;
  description: string | null;
  created_at: string;
  n_tasks: number;
  n_experiments: number;
  last_used_at: string | null;
}

export interface DatasetSummary extends DatasetVersion {
  n_versions: number;
}

export interface DatasetDetail extends DatasetVersion {
  versions: DatasetVersion[];
  experiments: ExperimentHead[];
}

export interface DatasetTask {
  id: string;
  input: Json;
  expected?: Json;
  metadata?: { [key: string]: Json };
}

export interface DatasetUpload {
  content: string;
  filename: string;
  format?: "jsonl" | "json" | "csv";
  name?: string;
  version?: string;
  description?: string;
  input_key?: string;
  expected_key?: string;
  id_key?: string;
}

export interface DatasetPreview {
  name: string;
  format: "jsonl" | "json" | "csv";
  columns: string[];
  n_tasks: number;
  suite_hash: string;
  version: string;
  dataset_exists: boolean;
  identical_version: string | null;
  tasks: DatasetTask[];
}

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      // not JSON
    }
    throw new ApiError(response.status, message);
  }
  return response.json() as Promise<T>;
}

const q = encodeURIComponent;

export const api = {
  experiments: (name?: string) =>
    request<ExperimentHead[]>(`/api/experiments?limit=100${name ? `&name=${q(name)}` : ""}`),
  experiment: (ref: string) => request<ExperimentDetail>(`/api/experiments/${q(ref)}`),
  compare: (baseline: string, candidate: string) =>
    request<Comparison>(`/api/compare?baseline=${q(baseline)}&candidate=${q(candidate)}`),
  runs: () => request<RunRecord[]>(`/api/runs?limit=100`),
  run: (ref: string) => request<RunDetail>(`/api/runs/${q(ref)}`),
  labeling: (ref: string, rubric: string, labeler: string) =>
    request<Labeling>(`/api/experiments/${q(ref)}/labeling?rubric=${q(rubric)}&labeler=${q(labeler)}`),
  saveLabel: (body: { run_id: string; rubric: string; labeler: string; label: string; note: string | null }) =>
    request<{ ok: boolean; label: string }>(`/api/labels`, { method: "POST", body: JSON.stringify(body) }),
  calibration: (ref: string, rubric: string) =>
    request<Calibration>(`/api/experiments/${q(ref)}/calibration?rubric=${q(rubric)}`),
  health: () => request<{ ok: boolean; version: string }>(`/api/health`),
  overview: () => request<Overview>(`/api/overview`),
  datasets: () => request<DatasetSummary[]>(`/api/datasets`),
  dataset: (name: string, version?: string | null) =>
    request<DatasetDetail>(`/api/datasets/${q(name)}${version ? `?version=${q(version)}` : ""}`),
  datasetTasks: (name: string, version: string, offset: number, limit: number, search: string) =>
    request<{ total: number; offset: number; tasks: DatasetTask[] }>(
      `/api/datasets/${q(name)}/tasks?version=${q(version)}&offset=${offset}&limit=${limit}${search ? `&q=${q(search)}` : ""}`,
    ),
  previewDataset: (body: DatasetUpload) =>
    request<DatasetPreview>(`/api/datasets/preview`, { method: "POST", body: JSON.stringify(body) }),
  importDataset: (body: DatasetUpload) =>
    request<DatasetVersion & { created: boolean }>(`/api/datasets`, { method: "POST", body: JSON.stringify(body) }),
  deleteDatasetVersion: (name: string, version: string) =>
    request<{ ok: boolean; remaining_versions: number }>(`/api/datasets/${q(name)}/versions/${q(version)}`, {
      method: "DELETE",
    }),
  exportUrl: (name: string, version: string) => `/api/datasets/${q(name)}/export?version=${q(version)}`,
};
