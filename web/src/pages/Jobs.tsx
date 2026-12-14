import { useEffect, useState } from "react";
import { api, Job } from "../api";
import { Await, Empty, Failed } from "../components/States";
import { useLoad } from "../lib/useLoad";

const PRESETS: { label: string; needs: string; kind: string; args: string[] }[] = [
  { label: "PPO on CartPole", needs: "CPU, about a minute", kind: "train-ppo", args: ["--env", "cartpole", "--steps", "100000"] },
  { label: "PPO on trading", needs: "CPU, a few minutes", kind: "train-ppo", args: ["--env", "trading", "--steps", "300000"] },
  { label: "GRPO on SQL", needs: "GPU", kind: "train-grpo", args: ["--config", "configs/grpo_sql.yaml"] },
  { label: "Evaluate the base model", needs: "GPU", kind: "eval", args: ["--envs", "sql,code,math,market", "--n", "50"] },
];

export default function Jobs() {
  const jobs = useLoad(api.jobs, []);
  const [open, setOpen] = useState<number | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const t = setInterval(jobs.retry, 3000);
    return () => clearInterval(t);
  }, []);
  const launch = async (kind: string, args: string[]) => {
    setBusy(true);
    setError("");
    try {
      setOpen((await api.createJob(kind, args)).id);
      jobs.retry();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  };
  return (
    <>
      <header className="page-head">
        <h1>Jobs</h1>
        <p>Start training or evaluation on the machine that runs this server, and read the logs.</p>
      </header>
      <div className="stack">
        <section className="panel" aria-labelledby="launch">
          <h2 id="launch">Start a job</h2>
          <div className="presets">
            {PRESETS.map((p) => (
              <button key={p.label} disabled={busy} onClick={() => launch(p.kind, p.args)}>
                <b>{p.label}</b>
                <small>{p.needs}</small>
              </button>
            ))}
          </div>
          {error && <Failed what="the job" error={error} />}
        </section>
        <section className="panel jobs" aria-labelledby="history">
          <h2 id="history">History</h2>
          {jobs.data ? (
            jobs.data.length ? (
              <JobTable jobs={jobs.data} open={open} onOpen={setOpen} />
            ) : (
              <Empty title="No jobs yet">
                <p>Start one above. Its status and log show up here.</p>
              </Empty>
            )
          ) : (
            <Await load={jobs} what="jobs">
              {() => null}
            </Await>
          )}
          {jobs.data && jobs.error && <Failed what="jobs" error={jobs.error} />}
        </section>
        {open !== null && <Log id={open} running={jobs.data?.find((j) => j.id === open)?.status === "running"} />}
      </div>
    </>
  );
}

function JobTable({ jobs, open, onOpen }: { jobs: Job[]; open: number | null; onOpen: (id: number | null) => void }) {
  return (
    <div className="scroll-x">
      <table className="data">
        <thead>
          <tr>
            <th scope="col">Job</th>
            <th scope="col">Command</th>
            <th scope="col">Status</th>
            <th scope="col">
              <span className="sr-only">Log</span>
            </th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id}>
              <th scope="row">{j.id}</th>
              <td>
                <code>
                  {j.kind} {j.args.join(" ")}
                </code>
              </td>
              <td>
                <span className={`badge ${j.status.split("(")[0]}`}>{j.status}</span>
              </td>
              <td className="n">
                <button aria-expanded={open === j.id} onClick={() => onOpen(open === j.id ? null : j.id)}>
                  {open === j.id ? "Hide log" : "Show log"}
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Log({ id, running }: { id: number; running: boolean }) {
  const log = useLoad(() => api.jobLog(id), [id, running]);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(log.retry, 2000);
    return () => clearInterval(t);
  }, [id, running]);
  return (
    <section className="panel" aria-labelledby="log">
      <h2 id="log">Log of job {id}</h2>
      {log.data ? (
        <pre className="log" tabIndex={0}>
          {log.data.lines.join("\n") || "Nothing written yet."}
        </pre>
      ) : (
        <Await load={log} what="the log">
          {() => null}
        </Await>
      )}
    </section>
  );
}
