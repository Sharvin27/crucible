import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { api, apiKey } from "./api";
import { Icon } from "./components/Icon";
import { Loading } from "./components/States";
import { href, Page, PAGES, useRoute } from "./lib/router";
import { useTheme } from "./lib/theme";
import Compare from "./pages/Compare";
import Habits from "./pages/Habits";
import Jobs from "./pages/Jobs";
import Models from "./pages/Models";
import Overview from "./pages/Overview";
import Playground from "./pages/Playground";

const Runs = lazy(() => import("./pages/Runs")); // carries the chart library, which the other pages do not need

type Health = { version: string; active_sessions: number };

export default function App() {
  const { page, params } = useRoute();
  const [theme, toggleTheme] = useTheme();
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const main = useRef<HTMLElement>(null);
  const firstPage = useRef(true);

  useEffect(() => {
    const check = () => api.health().then(setHealth, () => setHealth(null));
    check();
    const t = setInterval(check, 10_000);
    return () => clearInterval(t);
  }, []);
  useEffect(() => {
    document.title = page === "overview" ? "Crucible" : `${PAGES[page]} | Crucible`;
    if (firstPage.current) {
      firstPage.current = false;
      return;
    }
    window.scrollTo(0, 0);
    main.current?.focus({ preventScroll: true }); // screen readers start at the new page, not at the old link
  }, [page]);

  return (
    <>
      <a className="skip" href="#main" onClick={(e) => (e.preventDefault(), main.current?.focus())}>
        Skip to content
      </a>
      <header className="top">
        <a className="brand" href={href("overview")}>
          <svg viewBox="0 0 10 10" aria-hidden>
            <path d="M5 0l5 5-5 5-5-5z" />
          </svg>
          Crucible
        </a>
        <nav aria-label="Pages">
          {(Object.keys(PAGES) as Page[]).map((p) => (
            <a key={p} href={href(p)} aria-current={p === page ? "page" : undefined}>
              {PAGES[p]}
            </a>
          ))}
        </nav>
        <div className="top-tools">
          <button className="icon-button" onClick={toggleTheme} aria-label={`Switch to the ${theme === "dark" ? "light" : "dark"} theme`}>
            <Icon name={theme === "dark" ? "sun" : "moon"} />
          </button>
          <Settings health={health} />
        </div>
      </header>
      <main ref={main} tabIndex={-1} id="main" className={`page-${page}`}>
        {health === null && (
          <p className="offline" role="alert">
            <Icon name="warning" /> The Crucible API is not answering. Start it with <code>crucible serve</code>.
          </p>
        )}
        <Suspense fallback={<Loading what="the page" />}>
          {page === "overview" && <Overview />}
          {page === "models" && <Models />}
          {page === "compare" && <Compare params={params} />}
          {page === "habits" && <Habits />}
          {page === "runs" && <Runs />}
          {page === "playground" && <Playground />}
          {page === "jobs" && <Jobs />}
        </Suspense>
      </main>
    </>
  );
}

function Settings({ health }: { health: Health | null | undefined }) {
  const [key, setKey] = useState(apiKey.get());
  const box = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const close = (e: Event) => {
      const outside = e instanceof KeyboardEvent ? e.key === "Escape" : !box.current?.contains(e.target as Node);
      if (outside && box.current) box.current.open = false;
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, []);
  return (
    <details className="settings" ref={box}>
      <summary className="icon-button" aria-label="Settings">
        <Icon name="gear" />
      </summary>
      <div className="panel">
        <p>
          <i className={`status ${health ? "ok" : "down"}`} aria-hidden />
          {health ? `API online, version ${health.version}` : health === null ? "API offline" : "Checking the API"}
        </p>
        <label className="field">
          <span>API key</span>
          <input
            type="password"
            autoComplete="off"
            value={key}
            onChange={(e) => {
              setKey(e.target.value);
              apiKey.set(e.target.value);
            }}
          />
        </label>
        <p className="note">Only needed if the server was started with CRUCIBLE_API_KEY. It is stored in this browser.</p>
      </div>
    </details>
  );
}
