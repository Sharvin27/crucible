import { useState } from "react";
import type { Run, Series } from "../api";
import { envText, inOrder } from "../lib/envs";
import { baseName, num, pct } from "../lib/format";
import { Heatmap } from "./Heatmap";
import { MetricChart, Point, Trace } from "./MetricChart";
import { Choice } from "./States";

export type Shown = { run: Run; color: string; series: Series };

const points = (s: Series, key: string): Point[] => (s[key] ?? []) as Point[];

/** Test scores logged during training, with the interval the trainer stored next to them. */
function tested(s: Series, env: string): Point[] {
  const lo = new Map(s[`eval/${env}/success_lo`]);
  const hi = new Map(s[`eval/${env}/success_hi`]);
  return points(s, `eval/${env}/success`).map(([step, v]) => [step, v, lo.get(step), hi.get(step)]);
}

/** "69.1% → 81.3%" with the steps underneath; one value when there is only one. */
function Change({ points: p, percent }: { points: Point[]; percent?: boolean }) {
  if (!p.length) return <>-</>;
  const show = (v: number) => (percent ? pct(v) : num(v));
  const [first, last] = [p[0], p[p.length - 1]];
  return (
    <>
      <b>
        {show(first[1])}
        {p.length > 1 && ` → ${show(last[1])}`}
      </b>
      <small>{p.length > 1 ? `step ${first[0]} → ${last[0]}` : `step ${first[0]}`}</small>
    </>
  );
}

/** The story of one or more GRPO runs: does it get better, can it still learn, what does it practise. */
export function GrpoView({ shown }: { shown: Shown[] }) {
  const several = shown.length > 1;
  const name = (run: Run, what: string) => (several ? `${run.name}, ${what}` : what);
  const keys = [...new Set(shown.flatMap((s) => Object.keys(s.series)))];
  const envs = inOrder(
    keys.map((k) => (k.match(/^rollout\/(.+)_success$/) ?? k.match(/^eval\/([^/]+)\/success$/))?.[1]).filter((e) => e !== undefined),
  ).filter((e) => e !== "mean");
  const span: [number, number] = [0, Math.max(1, ...shown.map((s) => s.run.last_step ?? 0))];

  const success = (env: string): Trace[] =>
    shown.flatMap(({ run, color, series }) => [
      {
        key: `${run.id}:train`,
        name: name(run, "of training attempts"),
        color,
        points: points(series, env === "all" ? "rollout/success" : `rollout/${env}_success`),
      },
      {
        key: `${run.id}:test`,
        name: name(run, "of held-out tasks"),
        color,
        dots: true,
        points: env === "all" ? points(series, "eval/mean/success") : tested(series, env),
      },
    ]);
  const single = (metric: string): Trace[] =>
    shown.map(({ run, color, series }) => ({ key: `${run.id}`, name: run.name, color, points: points(series, metric) }));
  const evalTasks = [...new Set(shown.map((s) => s.run.config.eval_tasks).filter(Boolean))].join(" or ");

  return (
    <>
      <section className="panel" aria-label="Selected runs">
        <div className="scroll-x">
          <table className="data facts">
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col">Steps</th>
                <th scope="col">Held-out tasks solved</th>
                <th scope="col">Groups that still teach</th>
                <th scope="col">Entropy</th>
                <th scope="col">Setup</th>
              </tr>
            </thead>
            <tbody>
              {shown.map(({ run, color, series }) => (
                <tr key={run.id}>
                  <th scope="row">
                    <i className="swatch" style={{ background: color }} aria-hidden /> {run.name}
                  </th>
                  <td>
                    <b>{run.last_step ?? 0}</b>
                    {typeof run.config.steps === "number" && <small>of {run.config.steps} planned</small>}
                  </td>
                  <td>
                    <Change points={points(series, "eval/mean/success")} percent />
                  </td>
                  <td>
                    <Change points={points(series, "train/kept_frac")} percent />
                  </td>
                  <td>
                    <Change points={points(series, "train/entropy")} />
                  </td>
                  <td>
                    {baseName(run.config.model) || "-"}
                    <small>
                      {[
                        run.config.tasks_per_step && `${run.config.tasks_per_step} tasks × ${run.config.group_size} attempts per step`,
                        run.config.seed !== undefined && `seed ${run.config.seed}`,
                      ]
                        .filter(Boolean)
                        .join(", ")}
                    </small>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel" aria-labelledby="better">
        <div className="panel-head">
          <h2 id="better">Is it getting better?</h2>
          <p className="legend" aria-hidden>
            <span>
              <i className="key dash" /> training attempts
            </span>
            <span>
              <i className="key dot" /> held-out tasks{evalTasks && `, ${evalTasks} per environment`}
            </span>
          </p>
        </div>
        <p className="note">
          Dots are the test: tasks the model never trains on, with 95% intervals. The line is practice, and it can fall while the model
          improves, because the curriculum keeps moving to harder tasks.
        </p>
        <div className="charts">
          <MetricChart title="All environments" traces={success("all")} percent span={span} />
          {envs.map((e) => (
            <MetricChart key={e} title={envText(e).label} traces={success(e)} percent span={span} />
          ))}
        </div>
      </section>

      <section className="panel" aria-labelledby="learning">
        <h2 id="learning">Can it still learn?</h2>
        <div className="charts wide">
          <MetricChart
            title="Groups that still teach"
            about="Share of tasks where some of the attempts succeeded and some failed. GRPO only learns from those."
            traces={single("train/kept_frac")}
            percent
            span={span}
          />
          <MetricChart
            title="Entropy"
            about="How varied the model's choices are. Near zero it repeats one way of answering and stops exploring."
            traces={single("train/entropy")}
            span={span}
          />
        </div>
      </section>

      <Curriculum shown={shown} />

      <section className="panel" aria-labelledby="side-effects">
        <h2 id="side-effects">Side effects to watch</h2>
        <div className="charts">
          <MetricChart title="Flagged as reward hacking" traces={single("rollout/hack_rate")} span={span} height={130} />
          <MetricChart title="Malformed messages per attempt" traces={single("rollout/invalid_turns")} span={span} height={130} />
          <MetricChart title="Tokens written per attempt" traces={single("rollout/policy_tokens")} span={span} height={130} />
        </div>
      </section>
    </>
  );
}

function Curriculum({ shown }: { shown: Shown[] }) {
  const usable = shown.filter((s) => Object.keys(s.series).some((k) => k.startsWith("curriculum/")));
  const [id, setId] = useState("");
  const current = usable.find((s) => String(s.run.id) === id) ?? usable[0];
  if (!current) return null;
  const found = Object.keys(current.series)
    .map((key) => key.match(/^curriculum\/(.+)_d(\d+)$/))
    .filter((m) => m !== null);
  const order = inOrder(found.map((m) => m[1]));
  const rows = found
    .sort((a, b) => order.indexOf(a[1]) - order.indexOf(b[1]) || Number(a[2]) - Number(b[2]))
    .map((m) => ({ label: `${envText(m[1]).short}, level ${m[2]}`, values: new Map(current.series[m[0]]) }));
  const steps = [...new Set(rows.flatMap((r) => [...r.values.keys()]))].sort((a, b) => a - b);
  return (
    <section className="panel" aria-labelledby="curriculum">
      <div className="panel-head">
        <h2 id="curriculum">What does it practise?</h2>
        {usable.length > 1 && (
          <Choice
            label="Run"
            value={String(current.run.id)}
            onChange={setId}
            options={usable.map((s) => ({ value: String(s.run.id), label: s.run.name }))}
          />
        )}
      </div>
      <p className="note">
        The trainer keeps a running estimate of success for every environment and level, starting from a neutral 50%. It practises
        most where the estimate is in the middle, and less where tasks are solved almost always or almost never.
      </p>
      <Heatmap rows={rows} steps={steps} label="Estimated success by environment and level" />
    </section>
  );
}
