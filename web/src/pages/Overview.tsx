import { useState } from "react";
import { api, PairTask, Results } from "../api";
import { AttemptView } from "../components/Attempt";
import { Icon } from "../components/Icon";
import { StageBars } from "../components/StageBars";
import { Await, Choice } from "../components/States";
import { envText } from "../lib/envs";
import { plural } from "../lib/format";
import { defaultPair, Headline, headlines, shortName, stageColor } from "../lib/models";
import { href } from "../lib/router";
import { useLoad } from "../lib/useLoad";
import { NoResults } from "./Models";

const PIPELINE = [
  {
    title: "Environments",
    text: "Code generates the tasks: a database to query, a buggy function, a word problem, a market. A program checks every answer.",
    link: { page: "playground", label: "Try a task yourself" },
  },
  {
    title: "Audit",
    text: "Scripted cheats and wrong methods try to earn reward. A shortcut that always works in training is reported before any run.",
    link: { page: "habits", label: "See the habits" },
  },
  {
    title: "SFT",
    text: "Supervised fine-tuning. The model studies worked solutions that passed the checks.",
    link: { page: "runs", label: "See training runs" },
  },
  {
    title: "GRPO",
    text: "Reinforcement learning. The model tries each task several times, and the attempts that beat the group average are reinforced.",
    link: { page: "runs", label: "See training runs" },
  },
  {
    title: "Held-out test",
    text: "The model is scored on tasks from a separate split that training never draws from.",
    link: { page: "models", label: "Compare all models" },
  },
] as const;

export default function Overview() {
  const results = useLoad(api.results, []);
  const all = results.data ? headlines(results.data) : [];
  const [chosen, setChosen] = useState("");
  const head = all.find((h) => h.family === chosen) ?? all[0];
  return (
    <div className="overview">
      <section className="hero">
        <div>
          <h1>Find the bad habits that reinforcement learning teaches, before you pay for the GPUs.</h1>
          <p className="lede">
            Crucible generates tasks with answers a program can check, audits them for shortcuts that training would reward, trains a
            model on them, and scores it on tasks it has never seen. When a model still fails, it names the wrong method behind the
            mistake.
          </p>
          <p className="actions">
            <a className="button primary" href={href("habits")}>
              See what training got wrong
            </a>
            <a className="button" href={href("compare")}>
              Watch two models solve one task
            </a>
          </p>
        </div>
        <div className="panel result">
          <Await load={results} what="results">
            {(r) => (head ? <Result results={r} head={head} all={all} onChoose={setChosen} /> : <NoResults results={r} />)}
          </Await>
        </div>
      </section>

      <section aria-labelledby="pipeline">
        <h2 id="pipeline">How a model is trained and tested</h2>
        <ol className="pipeline">
          {PIPELINE.map((s, i) => (
            <li key={s.title}>
              <span className="n" aria-hidden>
                {i + 1}
              </span>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
              <a href={href(s.link.page)}>{s.link.label}</a>
            </li>
          ))}
        </ol>
      </section>

      {head && <ByEnvironment head={head} />}
      {results.data && <Example results={results.data} />}

      <footer className="page-foot">
        Scores on this page are read from the evaluation files each time it loads. A model without a file is shown as missing.
      </footer>
    </div>
  );
}

function Result({ results, head, all, onChoose }: {
  results: Results;
  head: Headline;
  all: Headline[];
  onChoose: (family: string) => void;
}) {
  const first = head.scored[0];
  const envs = Object.keys(first.envs).length;
  return (
    <>
      <h2>Held-out tasks solved</h2>
      <p className="muted">
        {head.family}, {plural(first.overall.tasks, "task")} from {plural(envs, "environment")}
      </p>
      {all.length > 1 && (
        <Choice
          label="Model size"
          value={head.family}
          onChange={onChoose}
          options={all.map((h) => ({ value: h.family, label: h.family }))}
        />
      )}
      <StageBars stages={head.stages} average={head.average} large />
      <p className="note">
        {first.k === 1 ? "One attempt per task. " : ""}
        The thin line on each bar is the 95% interval. {results.problems.length > 0 && `${results.problems.length} file could not be read.`}
      </p>
    </>
  );
}

function ByEnvironment({ head }: { head: Headline }) {
  const envs = [...new Set(head.scored.flatMap((m) => Object.keys(m.envs)))];
  return (
    <section aria-labelledby="by-env">
      <div className="section-head">
        <h2 id="by-env">Results by environment</h2>
        <a href={href("models")}>All models and details</a>
      </div>
      <div className="env-grid">
        {envs.map((env) => {
          const text = envText(env);
          const tasks = [...new Set(head.scored.map((m) => m.envs[env]?.tasks).filter(Boolean))];
          return (
            <article className="panel" key={env}>
              <h3>{text.label}</h3>
              <p>{text.task}</p>
              <StageBars stages={head.stages} average={head.average} env={env} />
              <p className="note">
                {tasks.length === 1 && `${tasks[0]} held-out tasks. `}
                {text.note}
              </p>
            </article>
          );
        })}
      </div>
    </section>
  );
}

/** A task the first model failed and the second solved, preferring one the second solved in a few visible turns. */
function pickExample(tasks: PairTask[]): PairTask | undefined {
  const won = tasks.filter((t) => !t.a.success && t.b.success && t.b.turns >= 3);
  return won.sort((x, y) => Number(y.env === "sql") - Number(x.env === "sql") || x.b.turns - y.b.turns || x.seed - y.seed)[0];
}

function Example({ results }: { results: Results }) {
  const pair = defaultPair(results);
  const [a, b] = pair ?? [];
  const example = useLoad(async () => {
    if (!a || !b) return null;
    const { tasks } = await api.pairs(a.id, b.id);
    const task = pickExample(tasks);
    return task ? { total: tasks.length, task: await api.pair(a.id, b.id, task) } : null;
  }, [a?.id, b?.id]);
  if (!a || !b || example.data === null) return null;
  return (
    <section aria-labelledby="example">
      <div className="section-head">
        <h2 id="example">The same task, before and after training</h2>
        {example.data && (
          <a href={href("compare", { a: a.id, b: b.id })}>
            Browse all {example.data.total.toLocaleString("en-US")} tasks <Icon name="arrow" />
          </a>
        )}
      </div>
      <Await load={example} what="an example">
        {(d) =>
          d && (
            <>
              <blockquote className="question">
                <span className="tag">{envText(d.task.env).label}</span> {d.task.question}
              </blockquote>
              <div className="attempts">
                <AttemptView title={shortName(a, b)} color={stageColor(a)} env={d.task.env} attempt={d.task.a} expected={d.task.expected} />
                <AttemptView title={shortName(b, a)} color={stageColor(b)} env={d.task.env} attempt={d.task.b} expected={d.task.expected} />
              </div>
              <p className="note">
                Picked automatically: a task that {shortName(a, b)} failed and {shortName(b, a)} solved. The reverse also happens, and{" "}
                <a href={href("compare", { a: a.id, b: b.id, show: "a" })}>those tasks are listed too</a>.
              </p>
            </>
          )
        }
      </Await>
    </section>
  );
}
