import { useMemo } from "react";
import { CartesianGrid, ComposedChart, ErrorBar, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { num, pct } from "../lib/format";

export type Point = [step: number, value: number, lo?: number, hi?: number];
/** A line for values logged every step, or dots (with an interval when the file has one) for occasional tests. */
export type Trace = { key: string; name: string; color: string; points: Point[]; dots?: boolean };

type Row = { step: number } & Record<string, number | [number, number]>;

export function MetricChart({ title, about, traces, percent = false, height = 170, span }: {
  title: string;
  about?: string;
  traces: Trace[];
  percent?: boolean;
  height?: number;
  span?: [number, number]; // shared x range, so that charts next to each other line up
}) {
  const rows = useMemo(() => {
    const byStep = new Map<number, Row>();
    for (const t of traces)
      for (const [step, value, lo, hi] of t.points) {
        const row = byStep.get(step) ?? ({ step } as Row);
        row[t.key] = value;
        if (lo !== undefined && hi !== undefined) row[`${t.key}:ci`] = [value - lo, hi - value];
        byStep.set(step, row);
      }
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  }, [traces]);
  const format = percent ? (v: number) => pct(v) : num;
  const last = (t: Trace) => t.points[t.points.length - 1];
  return (
    <figure className="chart">
      <figcaption>
        <b>{title}</b>
        {about && <span>{about}</span>}
      </figcaption>
      <p className="sr-only">
        {traces
          .filter((t) => t.points.length)
          .map((t) => `${t.name}: ${format(t.points[0][1])} at step ${t.points[0][0]}, ${format(last(t)[1])} at step ${last(t)[0]}.`)
          .join(" ")}
      </p>
      <ResponsiveContainer width="100%" height={height}>
        <ComposedChart data={rows} syncId="runs" syncMethod="value" margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis
            dataKey="step"
            type="number"
            domain={span ?? ["dataMin", "dataMax"]}
            allowDecimals={false}
            stroke="var(--line-2)"
            tick={{ fill: "var(--ink-2)", fontSize: 11 }}
            tickLine={false}
            tickFormatter={(v: number) => (v >= 10_000 ? `${Math.round(v / 1000)}K` : String(v))}
          />
          <YAxis
            domain={percent ? [0, 1] : ["auto", "auto"]}
            ticks={percent ? [0, 0.5, 1] : undefined}
            width={44}
            stroke="var(--line-2)"
            tick={{ fill: "var(--ink-2)", fontSize: 11 }}
            tickLine={false}
            axisLine={false}
            tickFormatter={format}
          />
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: "var(--ink-2)", strokeWidth: 1 }}
            content={({ active, payload, label }) =>
              active && payload?.length ? (
                <div className="tip">
                  <span>Step {Number(label).toLocaleString("en-US")}</span>
                  {traces
                    .filter((t) => payload.some((p) => p.dataKey === t.key))
                    .map((t) => {
                      const [, value, lo, hi] = t.points.find((p) => p[0] === label)!;
                      return (
                        <span key={t.key}>
                          <i className={t.dots ? "dot" : "dash"} style={{ background: t.color }} />
                          <b>{format(value)}</b> {t.name}
                          {lo !== undefined && hi !== undefined && ` (${format(lo)} to ${format(hi)})`}
                        </span>
                      );
                    })}
                </div>
              ) : null
            }
          />
          {traces.map((t) => (
            <Line
              key={t.key}
              dataKey={t.key}
              stroke={t.color}
              strokeWidth={t.dots ? 0 : 2}
              strokeOpacity={t.dots ? 0 : 1}
              dot={t.dots || t.points.length === 1 ? { r: 5, fill: t.color, stroke: "var(--surface)", strokeWidth: 2, strokeOpacity: 1 } : false}
              activeDot={{ r: 5, fill: t.color, stroke: "var(--surface)", strokeWidth: 2, strokeOpacity: 1 }}
              connectNulls
              isAnimationActive={false}
            >
              {t.dots && <ErrorBar dataKey={`${t.key}:ci`} width={6} strokeWidth={1.5} stroke="var(--ink)" />}
            </Line>
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </figure>
  );
}
