import { useEffect, useReducer, useState } from "react";

export type Loaded<T> = { data?: T; error?: string; loading: boolean; retry: () => void };

/** Run an API call when `deps` change. While it reloads, the previous data stays available so the page does not jump. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]): Loaded<T> {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true });
  const [attempt, retry] = useReducer((n: number) => n + 1, 0);
  useEffect(() => {
    let current = true;
    setState((s) => ({ data: s.data, loading: true }));
    load().then(
      (data) => current && setState({ data, loading: false }),
      (e) => current && setState({ error: e instanceof Error ? e.message : String(e), loading: false }),
    );
    return () => {
      current = false;
    };
  }, [...deps, attempt]);
  return { ...state, retry };
}
