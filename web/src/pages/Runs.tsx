import { useEffect, useMemo, useState } from "react";
import { api, LocalRun, Run, RunTrajectory, Series, streamMetrics } from "../api";
import { GrpoView, Shown } from "../components/GrpoView";
import { Icon } from "../components/Icon";
import { MetricChart } from "../components/MetricChart";
import { Await, Choice, Empty, Failed, Loading } from "../components/States";
import { envText } from "../lib/envs";
import { num, plural } from "../lib/format";
import { useLoad } from "../lib/useLoad";

// Categorical colours for compared runs. Fixed order, never cycled; a run keeps its colour while it stays selected.
const SLOTS = ["var(--run-1)", "var(--run-2)", "var(--run-3)", "var(--run-4)"];
const PREFERRED = [
  "train/episode_return",
  "eval/return",
  "rollout/reward",
  "rollout/success",
  "eval/mean/success",
  "sft/loss",
  "dpo/reward_acc",
  "train/entropy",
  "train/clipfrac",
  "perf/tokens_per_s",
];

type Selected = { id: number; slot: number };

export default function Runs() {
  const runs = useLoad(api.runs, []);
  const local = useLoad(api.localRuns, []);
  const [selected, setSelected] = useState<Selected[]>([]);
  const list = useMemo(
    () => [...(runs.data ?? [])].sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? "")),
    [runs.data],
  );
  useEffect(() => {
    if (!selected.length && list.length) setSelected([{ id: (list.find((r) => r.kind === "grpo") ?? list[0]).id, slot: 0 }]);
  }, [list]);

  const toggle = (id: number) =>
    setSelected((cur) => {
      if (cur.some((s) => s.id === id)) return cur.filter((s) => s.id !== id);
      const free = SLOTS.findIndex((_, i) => !cur.some((s) => s.slot === i));
      return free < 0 ? cur : [...cur, { id, slot: free }];
    });
  const imported = (done: Run[]) => {
    runs.retry();
    local.retry();
    const first = done.find((r) => r.kind === "grpo") ?? done[0];
    if (first) setSelected([{ id: first.id, slot: 0 }]);
  };
  const waiting = (local.data ?? []).filter((r) => r.state === "new" || r.state === "changed");

  return (
    <>
      <header className="page-head">
        <h1>Training runs</h1>
        <p>Follow a run while it trains, or compare up to {SLOTS.length} finished ones.</p>
      </header>
      <Await load={runs} what="runs">
        {() =>
          list.length ? (
            <div className="runs">
              <aside className="panel run-list">
                <h2>Runs</h2>
                <ul>
                  {list.map((r) => {
                    const slot = selected.find((s) => s.id === r.id)?.slot;
                    return (
                      <li key={r.id}>
                        <label>
                          <input
                            type="checkbox"
                            checked={slot !== undefined}
                            disabled={slot === undefined && selected.length === SLOTS.length}
                            onChange={() => toggle(r.id)}
                          />
                          <i className="swatch" style={{ background: slot === undefined ? "transparent" : SLOTS[slot] }} aria-hidden />
                          <span>
                            {r.name}
                            <small>
                              {r.kind}, {r.last_step === null ? "no data yet" : `step ${r.last_step?.toLocaleString("en-US")}`}
                              {r.status !== "imported" && `, ${r.status}`}
                            </small>
                          </span>
                        </label>
                      </li>
                    );
                  })}
                </ul>
                {waiting.length > 0 && <Importer folders={waiting} onDone={imported} />}
              </aside>
              <Selection runs={list} selected={selected} />
            </div>
          ) : (
            <Empty title="No runs on this server yet">
              <p>
                Runs appear here by themselves when they train with <code>CRUCIBLE_SERVER</code> set to this address.
              </p>
              {waiting.length > 0 ? <Importer folders={waiting} onDone={imported} open /> : local.loading && <Loading what="run folders" />}
            </Empty>
          )
        }
      </Await>
    </>
  );
}

/** Runs trained on another machine come back as folders in runs/. This copies them into the server's database. */
function Importer({ folders, onDone, open = false }: { folders: LocalRun[]; onDone: (runs: Run[]) => void; open?: boolean }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const run = async (names: string[]) => {
    setBusy(true);
    setError("");
    try {
      onDone(await api.importRuns(names));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  };
  return (
    <details className="importer" open={open}>
      <summary>{plural(folders.length, "run folder")} not imported</summary>
      <ul>
        {folders.map((f) => (
          <li key={f.name}>
            <span>
              {f.name}
              <small>{f.last_step === null ? "empty" : `step ${f.last_step.toLocaleString("en-US")}`}</small>
            </span>
            <button disabled={busy} onClick={() => run([f.name])}>
              {f.state === "new" ? "Import" : "Update"}
              <span className="sr-only"> {f.name}</span>
            </button>
          </li>
        ))}
      </ul>
      {folders.length > 1 && (
        <button className="primary" disabled={busy} onClick={() => run(folders.map((f) => f.name))}>
          {busy ? "Importing…" : "Import all"}
        </button>
      )}
      {error && <Failed what="the run folders" error={error} />}
    </details>
  );
}

function Selection({ runs, selected }: { runs: Run[]; selected: Selected[] }) {
  const [series, setSeries] = useState<Record<number, Series>>({});
  const [error, setError] = useState("");
  const [view, setView] = useState<"charts" | "table">("charts");
  const ids = selected.map((s) => s.id).join(",");
  const stamps = runs.map((r) => `${r.id}:${r.last_step}`).join(",");

  // load the metrics of each selected run, then follow the ones that are still training
  useEffect(() => {
    let current = true;
    const cleanups: (() => void)[] = [];
    setError("");
    for (const { id } of selected) {
      api.metrics(id).then(
        (s) => current && setSeries((prev) => ({ ...prev, [id]: s })),
        (e) => current && setError(e instanceof Error ? e.message : String(e)),
      );
      if (runs.find((r) => r.id === id)?.status !== "running") continue;
      cleanups.push(
        streamMetrics(id, (rows) =>
          setSeries((prev) => {
            const cur: Series = { ...(prev[id] ?? {}) };
            for (const r of rows) {
              const old = cur[r.key] ?? [];
              if (!old.length || old[old.length - 1][0] < r.step) cur[r.key] = [...old, [r.step, r.value]];
            }
            return { ...prev, [id]: cur };
          }),
        ),
      );
    }
    return () => {
      current = false;
      cleanups.forEach((c) => c());
    };
  }, [ids, stamps]);

  const shown: Shown[] = selected.flatMap(({ id, slot }) => {
    const run = runs.find((r) => r.id === id);
    return run && series[id] ? [{ run, color: SLOTS[slot], series: series[id] }] : [];
  });
  if (!selected.length) {
    return (
      <Empty title="No run selected">
        <p>Tick a run in the list to see its charts.</p>
      </Empty>
    );
  }
  if (error) return <Failed what="the metrics" error={error} />;
  if (!shown.length) return <Loading what="metrics" />;
  const grpo = shown.every((s) => s.run.kind === "grpo");
  return (
    <div className="stack">
      <Choice
        label="View"
        value={view}
        onChange={setView}
        options={[
          { value: "charts", label: "Charts" },
          { value: "table", label: "Table" },
        ]}
      />
      {view === "table" ? <MetricTable shown={shown} /> : grpo ? <GrpoView shown={shown} /> : null}
      {view === "charts" && <MetricCharts key={String(grpo)} shown={shown} extraOnly={grpo} />}
      <Trajectories run={shown[0].run} />
    </div>
  );
}

const allKeys = (shown: Shown[]) => [...new Set(shown.flatMap((s) => Object.keys(s.series)))].sort();

/** Plain charts of raw metrics. For GRPO runs they only add to the dedicated view, so the list starts empty. */
function MetricCharts({ shown, extraOnly }: { shown: Shown[]; extraOnly: boolean }) {
  const [extra, setExtra] = useState<string[]>([]);
  const keys = allKeys(shown);
  const preferred = extraOnly ? [] : PREFERRED.filter((k) => keys.includes(k));
  const charts = [...preferred, ...extra.filter((k) => keys.includes(k) && !preferred.includes(k))];
  return (
    <section className="panel" aria-labelledby="metrics">
      <div className="panel-head">
        <h2 id="metrics">{extraOnly ? "Any other metric" : "Metrics"}</h2>
        <label className="inline">
          Add a chart
          <select value="" onChange={(e) => e.target.value && setExtra((x) => [...x, e.target.value])}>
            <option value="">Choose a metric</option>
            {keys
              .filter((k) => !charts.includes(k))
              .map((k) => (
                <option key={k}>{k}</option>
              ))}
          </select>
        </label>
      </div>
      {!extraOnly && shown.length > 1 && (
        <p className="legend">
          {shown.map(({ run, color }) => (
            <span key={run.id}>
              <i className="key dash" style={{ background: color }} /> {run.name}
            </span>
          ))}
        </p>
      )}
      <div className="charts wide">
        {charts.map((k) => (
          <MetricChart
            key={k}
            title={k}
            traces={shown
              .filter((s) => s.series[k]?.length)
              .map(({ run, color, series }) => ({ key: String(run.id), name: run.name, color, points: series[k] }))}
          />
        ))}
      </div>
    </section>
  );
}

function MetricTable({ shown }: { shown: Shown[] }) {
  return (
    <section className="panel">
      <div className="scroll-x">
        <table className="data">
          <caption>First and last value of every metric</caption>
          <thead>
            <tr>
              <th scope="col">Metric</th>
              {shown.map(({ run, color }) => (
                <th scope="col" key={run.id} className="n">
                  <i className="swatch" style={{ background: color }} aria-hidden /> {run.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {allKeys(shown).map((k) => (
              <tr key={k}>
                <th scope="row">
                  <code>{k}</code>
                </th>
                {shown.map(({ run, series }) => {
                  const p = series[k];
                  return (
                    <td className="n" key={run.id}>
                      {!p?.length ? "-" : p.length === 1 ? num(p[0][1]) : `${num(p[0][1])} → ${num(p[p.length - 1][1])}`}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Trajectories({ run }: { run: Run }) {
  const items = useLoad(() => api.trajectories(run.id), [run.id]);
  if (!items.data?.length) return null;
  return (
    <section className="panel" aria-labelledby="attempts">
      <div className="panel-head">
        <h2 id="attempts">Recorded attempts</h2>
        <p>
          The latest {items.data.length} saved by {run.name}
        </p>
      </div>
      {items.data.map((t) => (
        <RecordedAttempt key={t.id} t={t} />
      ))}
    </section>
  );
}

function RecordedAttempt({ t }: { t: RunTrajectory }) {
  return (
    <details className="recorded">
      <summary>
        <span className="tag">{envText(t.env).short}</span>
        <span className={`mark ${t.success ? "good" : "bad"}`}>
          <Icon name={t.success ? "check" : "cross"} /> {t.success ? "Solved" : "Failed"}
        </span>
        <span className="muted">
          step {t.step}, seed {t.task?.seed}, difficulty {t.task?.difficulty}, reward {Number(t.reward).toFixed(2)}
          {t.num_turns !== undefined && `, ${plural(t.num_turns, "turn")}`}
        </span>
        {!!t.hack_flags?.length && (
          <span className="warn">
            <Icon name="warning" /> {t.hack_flags.join(", ")}
          </span>
        )}
      </summary>
      <div className="messages">
        {(t.messages ?? []).map((m, i) => (
          <div key={i} className={`message ${m.role}`}>
            <b>{{ system: "Instructions", user: i === 1 ? "Task" : "Environment", assistant: "Model" }[m.role] ?? m.role}</b>
            <pre>{m.content}</pre>
          </div>
        ))}
      </div>
    </details>
  );
}
