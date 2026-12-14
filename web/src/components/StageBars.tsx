import type { CSSProperties } from "react";
import type { Average, Model, ReadyModel, Score } from "../api";
import { isReady, stageColor } from "../lib/models";
import { pct, range } from "../lib/format";

/** One bar per pipeline stage with its 95% interval. A stage without a result file keeps its row and says so. */
export function StageBars({ stages, average, env, large = false }: {
  stages: Model[];
  average?: Average;
  env?: string; // undefined = all environments together
  large?: boolean;
}) {
  const scoreOf = (m: ReadyModel): Score | undefined => (env ? m.envs[env] : m.overall);
  const mean = average && (env ? average.envs[env]?.success : average.overall.success);
  const bars = large ? stages : stages.filter((m) => isReady(m) && scoreOf(m)); // small charts name the missing ones in one line
  const missing = [...new Set(stages.filter((m) => !bars.includes(m)).map((m) => m.label))];
  return (
    <ul className={`bars${large ? " large" : ""}`}>
      {bars.map((m, i) => {
        const s = isReady(m) ? scoreOf(m) : undefined;
        return (
          <li key={m.id} style={{ "--i": i } as CSSProperties}>
            <span className="bar-name">
              {m.label}
              {m.recipe === "grpo" && <small>seed {m.seed}</small>}
            </span>
            {s ? (
              <>
                <span className="track" title={`95% interval ${range(s.lo, s.hi)}, ${s.tasks} tasks`}>
                  <i className="fill" style={{ width: pct(s.success, 3), background: stageColor(m) }} />
                  <i className="whisker" style={{ left: pct(s.lo, 3), width: pct(s.hi - s.lo, 3) }} />
                </span>
                <b className="bar-value">{pct(s.success)}</b>
              </>
            ) : (
              <span className="track missing">No result yet</span>
            )}
          </li>
        );
      })}
      {average && mean !== undefined && (
        <li className="average" style={{ "--i": stages.length } as CSSProperties}>
          <span className="bar-name">{average.label}</span>
          <span className="track">
            <i className="mean" style={{ left: pct(mean, 3) }} />
          </span>
          <b className="bar-value">{pct(mean)}</b>
        </li>
      )}
      {missing.length > 0 && <li className="none">No result yet: {missing.join(", ")}</li>}
    </ul>
  );
}
