import type { ReactNode } from "react";
import type { Loaded } from "../lib/useLoad";
import { Icon } from "./Icon";

export function Loading({ what }: { what: string }) {
  return (
    <div className="state" role="status">
      <span className="spinner" aria-hidden /> Loading {what}…
    </div>
  );
}

export function Failed({ what, error, retry }: { what: string; error: string; retry?: () => void }) {
  return (
    <div className="state failed" role="alert">
      <p>
        <Icon name="warning" /> <b>Could not load {what}.</b>
      </p>
      <p>{error}</p>
      {retry && <button onClick={retry}>Try again</button>}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state empty">
      <p>
        <b>{title}</b>
      </p>
      {children}
    </div>
  );
}

/** Loading, error and loaded states of one API call. During a reload the old content stays on screen, dimmed. */
export function Await<T>({ load, what, children }: { load: Loaded<T>; what: string; children: (data: T) => ReactNode }) {
  if (load.data === undefined) {
    return load.error ? <Failed what={what} error={load.error} retry={load.retry} /> : <Loading what={what} />;
  }
  return (
    <div className={load.loading ? "stale" : undefined} aria-busy={load.loading}>
      {load.error && <Failed what={what} error={load.error} retry={load.retry} />}
      {children(load.data)}
    </div>
  );
}

/** A row of toggle buttons where exactly one is on. */
export function Choice<T extends string>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: { value: T; label: ReactNode; count?: number }[];
  onChange: (value: T) => void;
}) {
  return (
    <div className="choice" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
          {o.count !== undefined && <span className="count">{o.count.toLocaleString("en-US")}</span>}
        </button>
      ))}
    </div>
  );
}
