import { useState } from "react";
import { api, Behaviour, Endings, Model, ReadyModel, Results } from "../api";
import { ScoreTable } from "../components/ScoreTable";
import { Await, Choice, Empty } from "../components/States";
import { envText } from "../lib/envs";
import { num, pct } from "../lib/format";
import { bySetting, defaultPair, fullName, isReady, stageColor } from "../lib/models";
import { href } from "../lib/router";
import { useLoad } from "../lib/useLoad";

const ENDINGS: { key: keyof Endings; label: string }[] = [
  { key: "solved", label: "Solved" },
  { key: "wrong", label: "Wrong answer" },
  { key: "turns", label: "Out of turns" },
  { key: "context", label: "Too long" },
];

export default function Models() {
  const results = useLoad(api.results, []);
  return (
    <>
      <header className="page-head">
        <h1>Models</h1>
        <p>
          Every model gets the same held-out tasks, so the rows can be compared directly. The mark is the share of tasks solved. The
          band around it is the 95% interval: the range the true rate is likely to be in, given the number of tasks.
        </p>
      </header>
      <Await load={results} what="results">
        {(r) => (r.models.some(isReady) ? <Comparison results={r} /> : <NoResults results={r} />)}
      </Await>
    </>
  );
}

export function NoResults({ results }: { results?: Results }) {
  return (
    <Empty title="No evaluation results yet">
      <p>
        This page reads the files that <code>crucible eval --out results/&lt;name&gt;.json</code> writes. It fills in by itself as
        soon as the first file is there.
      </p>
      {results && <Problems results={results} />}
    </Empty>
  );
}

function settingText(models: ReadyModel[]): string {
  const { difficulty, k } = models[0];
  const greedy = models.every((m) => m.decoding === "greedy");
  const attempts = k === 1 ? `one attempt per task${greedy ? ", no random sampling" : ""}` : `${k} sampled attempts per task`;
  return `Difficulty ${difficulty ?? "mixed"}, ${attempts}`;
}

function Comparison({ results }: { results: Results }) {
  const settings = bySetting(results.models);
  const pair = defaultPair(results);
  const warnings = results.models.filter(isReady).flatMap((m) => m.warnings.map((w) => `${fullName(m)}: ${w}`));
  return (
    <div className="stack">
      {settings.map((models, i) => {
        // planned models without a file belong to the main table
        const rows: Model[] = i === 0 ? results.models.filter((m) => !isReady(m) || models.includes(m)) : models;
        const ids = new Set(models.map((m) => m.id));
        return (
          <section className="panel" key={i} aria-labelledby={`scores-${i}`}>
            <div className="panel-head">
              <h2 id={`scores-${i}`}>Held-out tasks solved</h2>
              <p>{settingText(models)}</p>
            </div>
            <ScoreTable models={rows} averages={results.averages.filter((a) => a.members.every((id) => ids.has(id)))} />
            <p className="note">
              Intervals cover the luck of which tasks were drawn, not differences between training runs. That is why each seed is a
              separate row.
            </p>
          </section>
        );
      })}
      {pair && (
        <p>
          <a className="button primary" href={href("compare", { a: pair[0].id, b: pair[1].id })}>
            Compare answers side by side
          </a>
        </p>
      )}
      <Closer models={settings[0]} />
      {(warnings.length > 0 || results.problems.length > 0) && (
        <section className="panel">
          <h2>File problems</h2>
          <ul>
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
          <Problems results={results} />
        </section>
      )}
    </div>
  );
}

function Problems({ results }: { results: Results }) {
  if (!results.problems.length) return null;
  return (
    <ul>
      {results.problems.map((p) => (
        <li key={p.file}>
          <code>{p.file}</code> was skipped: {p.error}
        </li>
      ))}
    </ul>
  );
}

/** Totals over the chosen environments. Means are weighted by the number of tasks. */
function totals(m: ReadyModel, env: string) {
  const rows = env === "all" ? Object.values(m.envs) : m.envs[env] ? [m.envs[env]] : [];
  const tasks = rows.reduce((n, r) => n + r.tasks, 0);
  if (!tasks) return null;
  const endings = Object.fromEntries(
    ENDINGS.map(({ key }) => [key, rows.reduce((n, r) => n + r.endings[key], 0)]),
  ) as Endings;
  const mean = (key: keyof Behaviour) => rows.reduce((x, r) => x + r[key] * r.tasks, 0) / tasks;
  return { endings, attempts: Object.values(endings).reduce((a, b) => a + b, 0), mean };
}

function Closer({ models }: { models: ReadyModel[] }) {
  const [env, setEnv] = useState("all");
  const envs = [...new Set(models.flatMap((m) => Object.keys(m.envs)))];
  return (
    <section className="stack" aria-labelledby="closer">
      <div className="section-head">
        <h2 id="closer">Where the points come from</h2>
        <Choice
          label="Environment"
          value={env}
          onChange={setEnv}
          options={[{ value: "all", label: "All" }, ...envs.map((e) => ({ value: e, label: envText(e).short }))]}
        />
      </div>
      <div className="panel">
        <div className="panel-head">
          <h3>How attempts ended</h3>
          <p className="legend" aria-hidden>
            {ENDINGS.map((e) => (
              <span key={e.key}>
                <i className={`key ${e.key}`} /> {e.label}
              </span>
            ))}
          </p>
        </div>
        <div className="scroll-x">
          <table className="data endings">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" aria-hidden />
                {ENDINGS.map((e) => (
                  <th scope="col" className="n" key={e.key}>
                    {e.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const t = totals(m, env);
                return (
                  <tr key={m.id}>
                    <th scope="row">
                      {m.family} {m.label} <small>{m.detail}</small>
                    </th>
                    <td aria-hidden>
                      {t && (
                        <span className="segments">
                          {ENDINGS.filter((e) => t.endings[e.key] > 0).map((e) => (
                            <i
                              key={e.key}
                              className={e.key}
                              style={{ flexGrow: t.endings[e.key] }}
                              title={`${e.label}: ${t.endings[e.key]} of ${t.attempts}`}
                            />
                          ))}
                        </span>
                      )}
                    </td>
                    {ENDINGS.map((e) => (
                      <td className="n" key={e.key}>
                        {t ? t.endings[e.key] : "-"}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="note">
          Out of turns: no answer before the turn limit. Too long: the conversation no longer fitted in the model&apos;s context.
        </p>
      </div>
      <div className="panel">
        <div className="panel-head">
          <h3>How they work</h3>
          <p>Average per attempt, counted from the saved conversations</p>
        </div>
        <div className="scroll-x">
          <table className="data">
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col" className="n">
                  Reward
                </th>
                <th scope="col" className="n">
                  Turns
                </th>
                <th scope="col" className="n">
                  Tool calls
                </th>
                <th scope="col" className="n">
                  Well formed
                </th>
                <th scope="col" className="n">
                  Flagged
                </th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const t = totals(m, env);
                return (
                  <tr key={m.id}>
                    <th scope="row">
                      <i className="swatch" style={{ background: stageColor(m) }} aria-hidden /> {m.family} {m.label}{" "}
                      <small>{m.detail}</small>
                    </th>
                    <td className="n">{t ? t.mean("reward").toFixed(2) : "-"}</td>
                    <td className="n">{t ? num(Number(t.mean("turns").toFixed(1))) : "-"}</td>
                    <td className="n">{t ? num(Number(t.mean("tool_calls").toFixed(1))) : "-"}</td>
                    <td className="n">{t ? pct(t.mean("clean_format")) : "-"}</td>
                    <td className="n">{t ? pct(t.mean("flagged")) : "-"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="note">
          Well formed: every message in the attempt was a valid tool call or answer. Flagged: the attempt looked like a
          shortcut, for example several answers at once or a SQL answer without a query.
        </p>
      </div>
    </section>
  );
}
