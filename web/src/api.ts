export type Run = {
  id: number;
  name: string;
  kind: string;
  status: string;
  config: Record<string, unknown>;
  created_at: string | null;
  last_step?: number | null;
  keys?: string[];
};
export type Series = Record<string, [number, number][]>;
export type Tool = { name: string; description: string; parameters: Record<string, { type?: string }> };
export type EnvInfo = { name: string; max_turns: number; doc: string; tools: Tool[] };
export type StepResult = { observation: string; reward: number; done: boolean; info: Record<string, unknown> };
export type Session = { session_id: string; observation: string; system_prompt: string; max_turns: number };
export type Job = { id: number; kind: string; args: string[]; status: string; pid: number | null };
export type Message = { role: string; content: string };
export type RunTrajectory = {
  id: number;
  step: number;
  env: string;
  reward: number;
  success?: boolean;
  num_turns?: number;
  hack_flags?: string[];
  task?: { seed?: number; difficulty?: number };
  messages?: Message[];
};
export type LocalRun = {
  name: string;
  last_step: number | null;
  records: number;
  state: "new" | "changed" | "imported" | "live";
};

// ---- evaluation results (results/*.json) ----
export type Endings = { solved: number; wrong: number; turns: number; context: number };
export type Behaviour = { reward: number; turns: number; tool_calls: number; clean_format: number; flagged: number };
export type Score = { tasks: number; success: number; lo: number; hi: number };
export type EnvScore = Score & Behaviour & { endings: Endings };
type ModelName = {
  id: string;
  name: string;
  family: string;
  recipe: string | null;
  variant: string;
  seed: number | null;
  step: number | null;
  decoding: string | null;
  label: string;
  short: string;
  detail: string;
  about: string;
};
export type ReadyModel = ModelName & {
  status: "ready";
  difficulty: number | null;
  k: number;
  envs: Record<string, EnvScore>;
  overall: Score;
  reference: string;
  different_tasks: string[];
  warnings: string[];
};
export type MissingModel = ModelName & { status: "missing" };
export type Model = ReadyModel | MissingModel;
export type Average = {
  members: string[];
  label: string;
  different_tasks: string[];
  envs: Record<string, { success: number } & Behaviour>;
  overall: { success: number };
};
export type Results = { models: Model[]; averages: Average[]; problems: { file: string; error: string }[] };

export type Habits = {
  training: {
    env: string;
    tasks: number;
    habits: Record<string, { punished_in_training: number; worst_test_cost: number; difficulty: number }>;
  }[];
  models: {
    id: string;
    family: string;
    label: string;
    detail: string;
    recipe: string | null;
    env: string;
    attempts: number;
    failed: number;
    no_answer: number;
    unexplained: number;
    habits: Record<string, number>;
    examples: Record<string, number>;
  }[];
};

export type Outcome = { success: boolean; reward: number | null; turns: number };
export type PairTask = { env: string; difficulty: number; seed: number; question: string; a: Outcome; b: Outcome };
export type Pairs = {
  a: string;
  b: string;
  tasks: PairTask[];
  unmatched: { only_a: number; only_b: number; different_task: number };
};
export type Step = {
  kind: "tool" | "answer" | "invalid";
  thought: string;
  tool: string | null;
  arguments: Record<string, unknown>;
  answer: string | null;
  raw: string;
  observation: string | null;
  error: boolean;
};
export type Attempt = Outcome & {
  ending: keyof Endings;
  tokens: number | null;
  hack_flags: string[];
  grading: Record<string, number | string | boolean>;
  steps: Step[];
};
export type Pair = {
  env: string;
  difficulty: number;
  seed: number;
  split: string;
  question: string;
  expected: unknown;
  a: Attempt;
  b: Attempt;
};

const KEY_STORAGE = "crucible_api_key";
export const apiKey = {
  get: () => localStorage.getItem(KEY_STORAGE) ?? "",
  set: (k: string) => localStorage.setItem(KEY_STORAGE, k),
};

/** Server errors as one readable sentence. */
async function problem(r: Response): Promise<string> {
  const text = await r.text();
  let detail = text;
  try {
    const body = JSON.parse(text) as { detail?: unknown };
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
  } catch {
    /* not JSON: keep the text */
  }
  if (r.status === 401) return "The server needs an API key. Add it under Settings, top right.";
  if (r.status >= 500 && !detail) return "The Crucible API is not answering. Is the server running?";
  return detail ? `${detail} (error ${r.status})` : `Request failed (error ${r.status})`;
}

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers: Record<string, string> = { "content-type": "application/json" };
  const k = apiKey.get();
  if (k) headers["x-api-key"] = k;
  let r: Response;
  try {
    r = await fetch(path, { ...init, headers });
  } catch {
    throw new Error("The Crucible API is not answering. Is the server running?");
  }
  if (!r.ok) throw new Error(await problem(r));
  return r.json() as Promise<T>;
}
const post = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });
const query = (params: Record<string, string>) => new URLSearchParams(params).toString();

export const api = {
  health: () => req<{ version: string; active_sessions: number }>("/healthz"),
  results: () => req<Results>("/api/results"),
  habits: () => req<Habits>("/api/habits"),
  pairs: (a: string, b: string) => req<Pairs>(`/api/results/pairs?${query({ a, b })}`),
  pair: (a: string, b: string, t: { env: string; difficulty: number; seed: number }) =>
    req<Pair>(`/api/results/pairs/${encodeURIComponent(t.env)}/${t.difficulty}/${t.seed}?${query({ a, b })}`),
  runs: () => req<Run[]>("/api/runs"),
  metrics: (id: number) => req<Series>(`/api/runs/${id}/metrics`),
  trajectories: (id: number, limit = 50) => req<RunTrajectory[]>(`/api/runs/${id}/trajectories?limit=${limit}`),
  localRuns: () => req<LocalRun[]>("/api/local-runs"),
  importRuns: (names: string[]) => req<Run[]>("/api/local-runs/import", post({ names })),
  envs: () => req<EnvInfo[]>("/api/envs"),
  createSession: (env: string, body: { seed: number; difficulty: number; split: string }) =>
    req<Session>(`/api/envs/${encodeURIComponent(env)}/sessions`, post(body)),
  step: (sid: string, action: string) => req<StepResult>(`/api/sessions/${sid}/step`, post({ action })),
  jobs: () => req<Job[]>("/api/jobs"),
  createJob: (kind: string, args: string[]) => req<Job>("/api/jobs", post({ kind, args })),
  jobLog: (id: number) => req<{ lines: string[] }>(`/api/jobs/${id}/log`),
};

/** Live metric stream: calls onRows with batches of {step,key,value}. Returns a cleanup fn. */
export function streamMetrics(runId: number, onRows: (rows: { step: number; key: string; value: number }[]) => void) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/runs/${runId}`);
  ws.onmessage = (e) => onRows(JSON.parse(e.data));
  return () => ws.close();
}
