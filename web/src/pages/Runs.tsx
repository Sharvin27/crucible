import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, Run, Series, streamMetrics } from "../api";

// Categorical slots (dark surface #191919), validated: lightness band, chroma, CVD + normal-vision separation, 3:1.
// Fixed order, never cycled; a slot follows the run for as long as it stays selected.
const SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05"];
const MAX_COMPARE = SLOTS.length;

const PREFERRED = [
  "rollout/reward",
  "rollout/success",
  "eval/mean/success",
  "train/kl",
  "train/entropy",
  "rollout/policy_tokens",
  "rollout/hack_rate",
  "train/clipfrac",
  "train/kept_frac",
  "perf/tokens_per_s",
  "train/episode_return",
  "sft/loss",
  "dpo/reward_acc",
];

const fmt = (v: number) =>
  v === 0 ? "0" : Math.abs(v) >= 1000 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(1);

type Selected = { id: number; slot: number };

export default function Runs() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [selected, setSelected] = useState<Selected[]>([]);
  const [series, setSeries] = useState<Record<number, Series>>({});
  const [extra, setExtra] = useState<string[]>([]);
  const [asTable, setAsTable] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.runs().then((r) => {
      setRuns(r);
      if (r.length && !selected.length) setSelected([{ id: r[0].id, slot: 0 }]);
    }).catch((e) => setErr(String(e)));
  }, []);

  // load metrics for each selected run; stream live updates for running ones
  useEffect(() => {
    const cleanups: (() => void)[] = [];
    for (const { id } of selected) {
      api.metrics(id).then((s) => setSeries((prev) => ({ ...prev, [id]: s })));
      const run = runs.find((r) => r.id === id);
      if (run?.status === "running") {
        cleanups.push(
          streamMetrics(id, (rows) =>
            setSeries((prev) => {
              const cur: Series = { ...(prev[id] ?? {}) };
              for (const r of rows) {
                const arr = cur[r.key] ? [...cur[r.key]] : [];
                if (!arr.length || arr[arr.length - 1][0] < r.step) arr.push([r.step, r.value]);
                cur[r.key] = arr;
              }
              return { ...prev, [id]: cur };
            }),
          ),
        );
      }
    }
    return () => cleanups.forEach((c) => c());
  }, [selected.map((s) => s.id).join(","), runs.length]);

  const toggle = (id: number) =>
    setSelected((cur) => {
      if (cur.some((s) => s.id === id)) return cur.filter((s) => s.id !== id);
      if (cur.length >= MAX_COMPARE) return cur;
      const used = new Set(cur.map((s) => s.slot));
      const slot = [0, 1, 2, 3].find((i) => !used.has(i))!;
      return [...cur, { id, slot }];
    });

  const allKeys = useMemo(() => {
    const ks = new Set<string>();
    selected.forEach(({ id }) => Object.keys(series[id] ?? {}).forEach((k) => ks.add(k)));
    return [...ks].sort();
  }, [series, selected]);
  const shown = [...PREFERRED.filter((k) => allKeys.includes(k)), ...extra.filter((k) => !PREFERRED.includes(k))];
  const runName = (id: number) => runs.find((r) => r.id === id)?.name ?? `run ${id}`;
  const primary = selected[0]?.id;

  return (
    <div className="runs">
      <aside className="panel runlist">
        <h3>Runs</h3>
        {err && <p className="error">{err}</p>}
        {!runs.length && !err && <p className="muted">No runs yet. Start one with <code>crucible train-ppo</code>.</p>}
        {runs.map((r) => {
          const sel = selected.find((s) => s.id === r.id);
          return (
            <label key={r.id} className={`runrow ${sel ? "sel" : ""}`}>
              <input type="checkbox" checked={!!sel} onChange={() => toggle(r.id)} />
              <span className="swatch" style={{ background: sel ? SLOTS[sel.slot] : "transparent" }} aria-hidden />
              <span className="rname">{r.name}</span>
              <span className={`badge ${r.status}`}>{r.kind} · {r.status}</span>
            </label>
          );
        })}
        <p className="muted small">Select up to {MAX_COMPARE} runs to compare.</p>
      </aside>

      <section className="content">
        <div className="toolbar">
          {selected.length >= 2 && (
            <div className="legend" aria-label="legend">
              {selected.map((s) => (
                <span key={s.id}>
                  <i style={{ background: SLOTS[s.slot] }} /> {runName(s.id)}
                </span>
              ))}
            </div>
          )}
          <select value="" onChange={(e) => e.target.value && setExtra((x) => [...x, e.target.value])}>
            <option value="">+ add metric</option>
            {allKeys.filter((k) => !shown.includes(k)).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          <button onClick={() => setAsTable((t) => !t)}>{asTable ? "charts" : "table"}</button>
        </div>

        {asTable ? (
          <table className="metrics-table">
            <thead>
              <tr>
                <th>metric</th>
                {selected.map((s) => <th key={s.id}>{runName(s.id)}</th>)}
              </tr>
            </thead>
            <tbody>
              {shown.map((k) => (
                <tr key={k}>
                  <td>{k}</td>
                  {selected.map((s) => {
                    const arr = series[s.id]?.[k];
                    return <td key={s.id}>{arr?.length ? fmt(arr[arr.length - 1][1]) : "-"}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <div className="grid">
            {shown.map((k) => (
              <MetricChart key={k} metric={k} selected={selected} series={series} runName={runName} />
            ))}
          </div>
        )}
        {primary !== undefined && <Trajectories runId={primary} />}
      </section>
    </div>
  );
}

function MetricChart({ metric, selected, series, runName }: {
  metric: string;
  selected: Selected[];
  series: Record<number, Series>;
  runName: (id: number) => string;
}) {
  const data = useMemo(() => {
    const byStep = new Map<number, Record<string, number>>();
    for (const { id } of selected)
      for (const [step, v] of series[id]?.[metric] ?? []) {
        const row = byStep.get(step) ?? { step };
        row[`r${id}`] = v;
        byStep.set(step, row);
      }
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  }, [metric, selected, series]);
  const multi = selected.length >= 2;
  // rank series by their final value (highest first) so end labels fan out in the same order as the lines
  const rank = useMemo(() => {
    const last = (id: number) => {
      const arr = series[id]?.[metric] ?? [];
      return arr.length ? arr[arr.length - 1][1] : -Infinity;
    };
    const order = [...selected].sort((a, b) => last(b.id) - last(a.id));
    return Object.fromEntries(order.map((s, i) => [s.id, i]));
  }, [metric, selected, series]);

  return (
    <figure className="panel chart">
      <figcaption>{metric}</figcaption>
      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={data} margin={{ top: 8, right: multi ? 64 : 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="#303030" vertical={false} />
          <XAxis dataKey="step" stroke="#474747" tick={{ fill: "#9c9c9c", fontSize: 11 }} tickLine={false} />
          <YAxis stroke="#474747" tick={{ fill: "#9c9c9c", fontSize: 11 }} tickLine={false} width={48} tickFormatter={fmt} />
          <Tooltip
            cursor={{ stroke: "#9c9c9c", strokeWidth: 1 }}
            contentStyle={{ background: "#0b0b0b", border: "1px solid #474747", color: "#efefef", fontSize: 12 }}
            labelFormatter={(s) => `step ${s}`}
            formatter={(v: number, name: string) => [fmt(v), runName(Number(name.slice(1)))]}
          />
          {selected.map((s) => (
            <Line
              key={s.id}
              dataKey={`r${s.id}`}
              stroke={SLOTS[s.slot]}
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 4, stroke: "#191919", strokeWidth: 2 }}
              connectNulls
              isAnimationActive={false}
              label={multi ? (p: any) => endLabel(p, data.length, runName(s.id), rank[s.id], selected.length) : undefined}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </figure>
  );
}

// Direct label at the end of each line (identity never by colour alone); text uses the text ink, not the series colour.
// Labels show the distinguishing *suffix* of the run name and are fanned out by final-value rank so converged lines don't collide.
function endLabel(p: { x: number; y: number; index: number }, n: number, name: string, rank: number, count: number) {
  if (p.index !== n - 1) return <g />;
  const short = name.length > 9 ? "…" + name.slice(-8) : name;
  return (
    <text x={p.x + 6} y={p.y} dy={4 + (rank - (count - 1) / 2) * 12} fill="#9c9c9c" fontSize={11}>
      {short}
    </text>
  );
}

function Trajectories({ runId }: { runId: number }) {
  const [items, setItems] = useState<any[]>([]);
  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => {
    api.trajectories(runId).then(setItems).catch(() => setItems([]));
  }, [runId]);
  if (!items.length) return null;
  return (
    <div className="panel trajs">
      <h3>Trajectories (latest)</h3>
      {items.map((t) => (
        <div key={t.id} className="traj">
          <button className="trajhead" onClick={() => setOpen(open === t.id ? null : t.id)}>
            <span>step {t.step}</span>
            <span>{t.env} · seed {t.task?.seed} · d{t.task?.difficulty}</span>
            <span className={t.success ? "pos" : "neg"}>{t.success ? "✓ solved" : "✗ failed"} · r={Number(t.reward).toFixed(2)}</span>
            <span>{t.num_turns} turns</span>
            {t.hack_flags?.length > 0 && <span className="warn">⚠ {t.hack_flags.join(", ")}</span>}
          </button>
          {open === t.id && (
            <div className="messages">
              {(t.messages ?? []).map((m: any, i: number) => (
                <div key={i} className={`msg ${m.role}`}>
                  <b>{m.role}</b>
                  <pre>{m.content}</pre>
                </div>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  );
}
