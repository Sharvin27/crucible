export type Run = {
  id: number;
  name: string;
  kind: string;
  status: string;
  config: Record<string, unknown>;
  created_at: string | null;
  keys?: string[];
};
export type Series = Record<string, [number, number][]>;
export type Tool = { name: string; description: string; parameters: Record<string, { type?: string }> };
export type EnvInfo = { name: string; max_turns: number; doc: string; tools: Tool[] };
export type StepResult = { observation: string; reward: number; done: boolean; info: Record<string, unknown> };
export type Job = { id: number; kind: string; args: string[]; status: string; pid: number | null };

const KEY_STORAGE = "crucible_api_key";
export const apiKey = {
  get: () => localStorage.getItem(KEY_STORAGE) ?? "",
  set: (k: string) => localStorage.setItem(KEY_STORAGE, k),
};

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "content-type": "application/json" };
  const k = apiKey.get();
  if (k) headers["x-api-key"] = k;
  const r = await fetch(path, { ...init, headers: { ...headers, ...(init.headers as object) } });
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json() as Promise<T>;
}

export const api = {
  runs: () => req<Run[]>("/api/runs"),
  run: (id: number) => req<Run>(`/api/runs/${id}`),
  metrics: (id: number) => req<Series>(`/api/runs/${id}/metrics`),
  trajectories: (id: number, limit = 50) => req<any[]>(`/api/runs/${id}/trajectories?limit=${limit}`),
  envs: () => req<EnvInfo[]>("/api/envs"),
  createSession: (env: string, body: { seed: number; difficulty: number; split: string }) =>
    req<{ session_id: string; observation: string; system_prompt: string; max_turns: number }>(
      `/api/envs/${env}/sessions`,
      { method: "POST", body: JSON.stringify(body) },
    ),
  step: (sid: string, action: string) =>
    req<StepResult>(`/api/sessions/${sid}/step`, { method: "POST", body: JSON.stringify({ action }) }),
  jobs: () => req<Job[]>("/api/jobs"),
  createJob: (kind: string, args: string[]) =>
    req<Job>("/api/jobs", { method: "POST", body: JSON.stringify({ kind, args }) }),
  jobLog: (id: number) => req<{ lines: string[] }>(`/api/jobs/${id}/log`),
  health: () => req<Record<string, unknown>>("/healthz"),
};

/** Live metric stream: calls onRows with batches of {step,key,value}. Returns a cleanup fn. */
export function streamMetrics(runId: number, onRows: (rows: { step: number; key: string; value: number }[]) => void) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/runs/${runId}`);
  ws.onmessage = (e) => onRows(JSON.parse(e.data));
  return () => ws.close();
}
