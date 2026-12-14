import { Fragment, useState } from "react";
import type { Average, Model, ReadyModel, Score } from "../api";
import { envText } from "../lib/envs";
import { pct, range } from "../lib/format";
import { averageAfter, isReady, stageColor } from "../lib/models";
import { Icon } from "./Icon";
import { Choice } from "./States";

const ALL = "all";

function Axis() {
  return (
    <span className="axis" aria-hidden>
      <i>0</i>
      <i>50</i>
      <i>100%</i>
    </span>
  );
}

function ScoreCell({ score, color, changed }: { score?: Score; color: string; changed: boolean }) {
  if (!score) return <span className="muted">not tested</span>;
  return (
    <>
      <span className="plot" aria-hidden title={`${Math.round(score.success * score.tasks)} of ${score.tasks} solved`}>
        <i className="interval" style={{ left: pct(score.lo, 3), width: pct(score.hi - score.lo, 3), background: color }} />
        <i className="score" style={{ left: pct(score.success, 3), background: color }} />
      </span>
      <b>{pct(score.success)}</b> <small>{range(score.lo, score.hi)}</small>
      {changed && (
        <small className="warn">
          <Icon name="warning" /> different tasks
        </small>
      )}
    </>
  );
}

/** Score-and-interval table: one row per model, one column per environment. The numbers are in the cells, so it is its own
 *  table view. On a phone only one column fits, picked with the buttons above. */
export function ScoreTable({ models, averages }: { models: Model[]; averages: Average[] }) {
  const [column, setColumn] = useState(ALL);
  const ready = models.filter(isReady);
  const envs = [...new Set(ready.flatMap((m) => Object.keys(m.envs)))];
  const columns = [ALL, ...envs];
  const tasks = (env: string) => {
    const counts = new Set(ready.map((m) => (env === ALL ? m.overall.tasks : m.envs[env]?.tasks)).filter(Boolean));
    return counts.size === 1 ? `${[...counts][0]} tasks` : "tasks differ, see below";
  };
  const scoreOf = (m: ReadyModel, col: string) => (col === ALL ? m.overall : m.envs[col]);
  const name = (col: string) => (col === ALL ? "All" : envText(col).short);
  const shown = (col: string) => (col === column ? undefined : "off"); // "off" only hides a column on a phone
  return (
    <div className="score-table">
      <div className="phone-only">
        <Choice label="Environment" value={column} onChange={setColumn} options={columns.map((c) => ({ value: c, label: name(c) }))} />
      </div>
      <table>
        <caption className="sr-only">Share of held-out tasks solved, with 95% Wilson intervals</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            {columns.map((c) => (
              <th scope="col" key={c} className={shown(c)}>
                {c === ALL ? "All environments" : envText(c).label}
                <small>{tasks(c)}</small>
                <Axis />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {models.map((m, i) => {
            const average = averageAfter(averages, m.id);
            return (
              <Fragment key={m.id}>
                {m.family !== models[i - 1]?.family && (
                  <tr className="family">
                    <th colSpan={columns.length + 1} scope="colgroup">
                      {m.family}
                    </th>
                  </tr>
                )}
                <tr>
                  <th scope="row">
                    {m.label}
                    <small>{m.detail || m.about}</small>
                  </th>
                  {isReady(m) ? (
                    columns.map((c) => (
                      <td key={c} className={shown(c)}>
                        <ScoreCell
                          score={scoreOf(m, c)}
                          color={stageColor(m)}
                          changed={c === ALL ? m.different_tasks.length > 0 : m.different_tasks.includes(c)}
                        />
                      </td>
                    ))
                  ) : (
                    <td colSpan={columns.length} className="missing">
                      Not evaluated yet.{" "}
                      <small>
                        Fills in when <code>results/{m.name}*.json</code> exists.
                      </small>
                    </td>
                  )}
                </tr>
                {average && (
                  <tr className="average">
                    <th scope="row">
                      {average.label}
                      <small>{m.label}, plain mean of the rows above</small>
                    </th>
                    {columns.map((c) => {
                      const mean = c === ALL ? average.overall.success : average.envs[c]?.success;
                      return (
                        <td key={c} className={shown(c)}>
                          {mean === undefined ? (
                            <span className="muted">not tested</span>
                          ) : (
                            <>
                              <span className="plot" aria-hidden>
                                <i className="mean" style={{ left: pct(mean, 3) }} />
                              </span>
                              <b>{pct(mean)}</b>
                            </>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                )}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
