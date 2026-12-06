import { useEffect, useState } from "react";
import { api, Job } from "../api";

const PRESETS: { label: string; kind: string; args: string[] }[] = [
  { label: "PPO · CartPole (CPU, ~1 min)", kind: "train-ppo", args: ["--env", "cartpole", "--steps", "100000"] },
  { label: "PPO · Trading (CPU)", kind: "train-ppo", args: ["--env", "trading", "--steps", "300000"] },
  { label: "GRPO · SQL (GPU)", kind: "train-grpo", args: ["--config", "configs/grpo_sql.yaml"] },
  { label: "Eval · base model (GPU)", kind: "eval", args: ["--envs", "sql,code,math,market", "--n", "50"] },
];

export default function Jobs() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [log, setLog] = useState<{ id: number; lines: string[] } | null>(null);
  const [err, setErr] = useState("");

  const refresh = () => api.jobs().then(setJobs).catch((e) => setErr(String(e)));
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => {
    if (!log) return;
    const t = setInterval(() => api.jobLog(log.id).then((r) => setLog({ id: log.id, lines: r.lines })), 2000);
    return () => clearInterval(t);
  }, [log?.id]);

  return (
    <div className="jobs">
      <div className="panel">
        <h3>Launch</h3>
        <div className="presets">
          {PRESETS.map((p) => (
            <button key={p.label} onClick={() => api.createJob(p.kind, p.args).then(refresh).catch((e) => setErr(String(e)))}>
              {p.label}
            </button>
          ))}
        </div>
        {err && <p className="error">{err}</p>}
      </div>
      <table className="metrics-table">
        <thead>
          <tr><th>id</th><th>kind</th><th>args</th><th>status</th><th /></tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id}>
              <td>{j.id}</td>
              <td>{j.kind}</td>
              <td><code>{j.args.join(" ")}</code></td>
              <td><span className={`badge ${j.status.split("(")[0]}`}>{j.status}</span></td>
              <td><button onClick={() => api.jobLog(j.id).then((r) => setLog({ id: j.id, lines: r.lines }))}>log</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      {log && (
        <div className="panel">
          <h3>Job {log.id} log</h3>
          <pre className="log">{log.lines.join("\n")}</pre>
        </div>
      )}
    </div>
  );
}
