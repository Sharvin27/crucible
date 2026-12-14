import { useState } from "react";
import { pct } from "../lib/format";

export type HeatRow = { label: string; values: Map<number, number> };
const SHADES = 13;

/** Values from 0 to 1 as one hue, low to high. The last value of each row is printed, the rest shows on hover. */
export function Heatmap({ rows, steps, label }: { rows: HeatRow[]; steps: number[]; label: string }) {
  const [at, setAt] = useState<{ row: number; step: number } | null>(null);
  const last = steps[steps.length - 1];
  const shown = at && rows[at.row].values.get(at.step);
  const shade = (v: number) => `var(--seq-${Math.round(Math.min(1, Math.max(0, v)) * (SHADES - 1))})`;
  return (
    <div className="heatmap">
      <p className="heat-read" aria-live="off">
        {at && shown !== undefined && shown !== null ? (
          <>
            <b>{pct(shown)}</b> {rows[at.row].label}, step {at.step}
          </>
        ) : (
          <>Point at a cell to read it</>
        )}
        <span className="scale" aria-hidden>
          0%
          {Array.from({ length: SHADES }, (_, i) => (
            <i key={i} style={{ background: `var(--seq-${i})` }} />
          ))}
          100%
        </span>
      </p>
      <div role="img" aria-label={`${label}. Values at step ${last}: ${rows.map((r) => `${r.label} ${pct(r.values.get(last) ?? 0)}`).join(", ")}`}>
        {rows.map((r, i) => (
          <div className="heat-row" key={r.label}>
            <span>{r.label}</span>
            <div
              style={{ gridTemplateColumns: `repeat(${steps.length}, minmax(0, 1fr))`, gap: steps.length > 80 ? 0 : 2 }}
              onPointerMove={(e) => {
                const box = e.currentTarget.getBoundingClientRect();
                const n = Math.floor(((e.clientX - box.left) / box.width) * steps.length);
                setAt({ row: i, step: steps[Math.min(steps.length - 1, Math.max(0, n))] });
              }}
              onPointerLeave={() => setAt(null)}
            >
              {steps.map((s) => {
                const v = r.values.get(s);
                return <i key={s} style={{ background: v === undefined ? "transparent" : shade(v) }} />;
              })}
            </div>
            <b>{r.values.has(last) ? pct(r.values.get(last)!, 0) : "-"}</b>
          </div>
        ))}
        <div className="heat-row heat-axis">
          <span />
          <div>
            <small>Step {steps[0]}</small>
            <small>{last}</small>
          </div>
          <b>
            <small>latest</small>
          </b>
        </div>
      </div>
    </div>
  );
}
