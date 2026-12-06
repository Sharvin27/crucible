import { useEffect, useState } from "react";
import { api, apiKey } from "./api";
import Runs from "./pages/Runs";
import Playground from "./pages/Playground";
import Jobs from "./pages/Jobs";

const TABS = ["runs", "playground", "jobs"] as const;
type Tab = (typeof TABS)[number];

function useHashTab(): [Tab, (t: Tab) => void] {
  const read = () => (TABS.find((t) => location.hash.startsWith(`#/${t}`)) ?? "runs") as Tab;
  const [tab, setTab] = useState<Tab>(read);
  useEffect(() => {
    const f = () => setTab(read());
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  return [tab, (t) => (location.hash = `#/${t}`)];
}

export default function App() {
  const [tab, setTab] = useHashTab();
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [key, setKey] = useState(apiKey.get());

  useEffect(() => {
    const f = () => api.health().then(setHealth).catch(() => setHealth(null));
    f();
    const t = setInterval(f, 5000);
    return () => clearInterval(t);
  }, []);

  return (
    <div className="shell">
      <header>
        <div className="brand">
          <span className="logo" aria-hidden>◆</span> Crucible
          <span className="sub">RL environments &amp; agent post-training</span>
        </div>
        <nav>
          {TABS.map((t) => (
            <button key={t} className={t === tab ? "active" : ""} onClick={() => setTab(t)}>
              {t}
            </button>
          ))}
        </nav>
        <div className="status">
          <span className={`dot ${health ? "ok" : "down"}`} aria-hidden />
          {health ? `API v${health.version} · ${health.active_sessions} sessions` : "API offline"}
          <input
            className="key"
            type="password"
            placeholder="API key"
            value={key}
            onChange={(e) => {
              setKey(e.target.value);
              apiKey.set(e.target.value);
            }}
          />
        </div>
      </header>
      <main>
        {tab === "runs" && <Runs />}
        {tab === "playground" && <Playground />}
        {tab === "jobs" && <Jobs />}
      </main>
    </div>
  );
}
