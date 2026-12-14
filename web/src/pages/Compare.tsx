import { KeyboardEvent, useEffect, useState } from "react";
import { api, Pairs, PairTask, ReadyModel, Results } from "../api";
import { AttemptView } from "../components/Attempt";
import { Icon } from "../components/Icon";
import { Await, Choice, Empty } from "../components/States";
import { envText } from "../lib/envs";
import { plural } from "../lib/format";
import { defaultPair, fullName, isReady, shortName, stageColor } from "../lib/models";
import { Params, replaceRoute } from "../lib/router";
import { useLoad } from "../lib/useLoad";
import { NoResults } from "./Models";

type Show = "all" | "b" | "a" | "both" | "neither";
const PAGE = 100;

const outcome = (t: PairTask): Show => (t.a.success ? (t.b.success ? "both" : "a") : t.b.success ? "b" : "neither");
const taskId = (t: PairTask) => `${t.env}-${t.difficulty}-${t.seed}`;

export default function Compare({ params }: { params: Params }) {
  const results = useLoad(api.results, []);
  return (
    <>
      <header className="page-head">
        <h1>Side by side</h1>
        <p>Two models, the same held-out task. Read what each one tried, what it got back, and where it went right or wrong.</p>
      </header>
      <Await load={results} what="results">
        {(r) => <Pick results={r} params={params} />}
      </Await>
    </>
  );
}

function Pick({ results, params }: { results: Results; params: Params }) {
  const models = results.models.filter(isReady).filter((m) => m.k === 1);
  const fallback = defaultPair(results);
  if (!fallback) {
    if (!models.length) return <NoResults results={results} />;
    return (
      <Empty title="A second model is needed">
        <p>Only {fullName(models[0])} has results so far. This page fills in when another evaluation file arrives.</p>
      </Empty>
    );
  }
  const a = models.find((m) => m.id === params.a) ?? fallback[0];
  const b = models.find((m) => m.id === params.b) ?? fallback[1];
  const go = (change: Params) => replaceRoute("compare", { ...params, a: a.id, b: b.id, ...change });
  return (
    <div className="stack">
      <div className="pickers">
        <ModelSelect label="First model" models={models} value={a} other={b} onChange={(id) => go({ a: id })} />
        <button className="icon-button" aria-label="Swap the two models" title="Swap" onClick={() => go({ a: b.id, b: a.id })}>
          <Icon name="swap" />
        </button>
        <ModelSelect label="Second model" models={models} value={b} other={a} onChange={(id) => go({ b: id })} />
      </div>
      <PairBrowser key={`${a.id} ${b.id}`} a={a} b={b} params={params} go={go} />
    </div>
  );
}

function ModelSelect({ label, models, value, other, onChange }: {
  label: string;
  models: ReadyModel[];
  value: ReadyModel;
  other: ReadyModel;
  onChange: (id: string) => void;
}) {
  return (
    <label className="field">
      <span>
        <i className="swatch" style={{ background: stageColor(value) }} aria-hidden /> {label}
      </span>
      <select value={value.id} onChange={(e) => onChange(e.target.value)}>
        {models.map((m) => (
          <option key={m.id} value={m.id} disabled={m.id === other.id}>
            {fullName(m)}
          </option>
        ))}
      </select>
    </label>
  );
}

function PairBrowser({ a, b, params, go }: { a: ReadyModel; b: ReadyModel; params: Params; go: (p: Params) => void }) {
  const pairs = useLoad(() => api.pairs(a.id, b.id), [a.id, b.id]);
  return (
    <Await load={pairs} what="the matched tasks">
      {(p) =>
        p.tasks.length ? (
          <Browser pairs={p} a={a} b={b} params={params} go={go} />
        ) : (
          <Empty title="These two models share no tasks">
            <p>They were scored on different tasks, so there is nothing to put side by side. Pick another pair.</p>
          </Empty>
        )
      }
    </Await>
  );
}

function Browser({ pairs, a, b, params, go }: {
  pairs: Pairs;
  a: ReadyModel;
  b: ReadyModel;
  params: Params;
  go: (p: Params) => void;
}) {
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const env = params.env ?? "all";
  const show = (["b", "a", "both", "neither"].includes(params.show) ? params.show : "all") as Show;
  const [nameA, nameB] = [shortName(a, b), shortName(b, a)];

  const words = search.trim().toLowerCase();
  const matching = words ? pairs.tasks.filter((t) => t.question.toLowerCase().includes(words)) : pairs.tasks;
  const inEnv = matching.filter((t) => env === "all" || t.env === env);
  const list = inEnv.filter((t) => show === "all" || outcome(t) === show);
  const index = Math.max(0, list.findIndex((t) => taskId(t) === params.task));
  const task = list[index] as PairTask | undefined;
  useEffect(() => setLimit(PAGE), [env, show, words]);

  const pick = (t: PairTask) => go({ task: taskId(t) });
  const count = (s: Show) => inEnv.filter((t) => s === "all" || outcome(t) === s).length;
  const envs = [...new Set(pairs.tasks.map((t) => t.env))];
  const { only_a, only_b, different_task } = pairs.unmatched;

  const onKeys = (e: KeyboardEvent<HTMLElement>) => {
    const move = e.key === "ArrowDown" ? 1 : e.key === "ArrowUp" ? -1 : 0;
    const rows = [...e.currentTarget.querySelectorAll<HTMLButtonElement>("button.task")];
    const next = move && rows[rows.indexOf(document.activeElement as HTMLButtonElement) + move];
    if (next) {
      e.preventDefault();
      next.focus();
      next.click();
    }
  };

  return (
    <div className="stack">
      <div className="filters">
        <Choice
          label="Environment"
          value={env}
          onChange={(v) => go({ env: v === "all" ? "" : v, task: "" })}
          options={[
            { value: "all", label: "All", count: matching.length },
            ...envs.map((e) => ({ value: e, label: envText(e).short, count: matching.filter((t) => t.env === e).length })),
          ]}
        />
        <Choice<Show>
          label="Outcome"
          value={show}
          onChange={(v) => go({ show: v === "all" ? "" : v, task: "" })}
          options={[
            { value: "all", label: "Any outcome", count: count("all") },
            { value: "b", label: `${nameA} failed, ${nameB} solved`, count: count("b") },
            { value: "a", label: `${nameA} solved, ${nameB} failed`, count: count("a") },
            { value: "both", label: "Both solved", count: count("both") },
            { value: "neither", label: "Both failed", count: count("neither") },
          ]}
        />
      </div>
      <p className="note">
        {plural(pairs.tasks.length, "task")} matched by environment, seed and difficulty, with identical wording.
        {only_a + only_b + different_task > 0 &&
          ` Left out: ${only_a} only given to ${nameA}, ${only_b} only given to ${nameB}, ${different_task} that share a seed but are different tasks.`}
      </p>
      <div className="browser">
        <nav className="task-list" aria-label="Tasks" onKeyDown={onKeys}>
          <input
            type="search"
            placeholder="Search the questions"
            aria-label="Search the questions"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <ul>
            {list.slice(0, limit).map((t) => (
              <li key={taskId(t)}>
                <button className="task" aria-current={t === task || undefined} onClick={() => pick(t)}>
                  <span className="task-head">
                    <span className="tag">{envText(t.env).short}</span> {t.seed}
                    <Mark name={nameA} ok={t.a.success} />
                    <Mark name={nameB} ok={t.b.success} />
                  </span>
                  <span className="task-text">{t.question}</span>
                </button>
              </li>
            ))}
          </ul>
          {list.length > limit && <button onClick={() => setLimit(limit + PAGE)}>Show {Math.min(PAGE, list.length - limit)} more</button>}
          {!list.length && <p className="muted">No task matches these filters.</p>}
        </nav>
        {task ? (
          <Detail
            a={a}
            b={b}
            task={task}
            position={`${index + 1} of ${list.length.toLocaleString("en-US")}`}
            onPrevious={index > 0 ? () => pick(list[index - 1]) : undefined}
            onNext={index < list.length - 1 ? () => pick(list[index + 1]) : undefined}
          />
        ) : (
          <Empty title="Nothing to show">
            <p>Change the filters to see a task.</p>
          </Empty>
        )}
      </div>
    </div>
  );
}

function Mark({ name, ok }: { name: string; ok: boolean }) {
  return (
    <span className={`mark ${ok ? "good" : "bad"}`}>
      <Icon name={ok ? "check" : "cross"} /> {name}
      <span className="sr-only">{ok ? " solved it" : " failed"}</span>
    </span>
  );
}

function Detail({ a, b, task, position, onPrevious, onNext }: {
  a: ReadyModel;
  b: ReadyModel;
  task: PairTask;
  position: string;
  onPrevious?: () => void;
  onNext?: () => void;
}) {
  const [side, setSide] = useState<"a" | "b">("b");
  const pair = useLoad(() => api.pair(a.id, b.id, task), [a.id, b.id, taskId(task)]);
  const [nameA, nameB] = [shortName(a, b), shortName(b, a)];
  return (
    <section className="detail" aria-label="Selected task">
      <div className="stepper">
        <button onClick={onPrevious} disabled={!onPrevious}>
          Previous
        </button>
        <span className="muted">{position}</span>
        <button onClick={onNext} disabled={!onNext}>
          Next
        </button>
      </div>
      <Await load={pair} what="both attempts">
        {(p) => (
          <>
            <blockquote className="question">
              <span className="tag">{envText(p.env).label}</span>{" "}
              <small>
                Task {p.seed}, difficulty {p.difficulty}
              </small>
              <br />
              {p.question}
            </blockquote>
            <div className="phone-only">
              <Choice
                label="Model shown"
                value={side}
                onChange={setSide}
                options={[
                  { value: "a", label: <Mark name={nameA} ok={p.a.success} /> },
                  { value: "b", label: <Mark name={nameB} ok={p.b.success} /> },
                ]}
              />
            </div>
            <div className={`attempts show-${side}`}>
              <AttemptView title={nameA} color={stageColor(a)} env={p.env} attempt={p.a} expected={p.expected} />
              <AttemptView title={nameB} color={stageColor(b)} env={p.env} attempt={p.b} expected={p.expected} />
            </div>
          </>
        )}
      </Await>
    </section>
  );
}
