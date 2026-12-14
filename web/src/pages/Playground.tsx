import { FormEvent, useEffect, useRef, useState } from "react";
import { api, EnvInfo, Session, Tool } from "../api";
import { Text } from "../components/Attempt";
import { Icon } from "../components/Icon";
import { Await, Choice, Empty, Failed } from "../components/States";
import { envText, inOrder } from "../lib/envs";
import { plural } from "../lib/format";
import { useLoad } from "../lib/useLoad";

type Turn = { action: string; reply: string | null };
type Result = { success: boolean; reward: number; info: Record<string, unknown> };

/** Act as the agent: same tasks, same tools and same message format as the model gets. */
export default function Playground() {
  const envs = useLoad(api.envs, []);
  return (
    <>
      <header className="page-head">
        <h1>Playground</h1>
        <p>Solve a task yourself, with exactly the instructions, tools and message format that the model gets.</p>
      </header>
      <Await load={envs} what="environments">
        {(list) => (list.length ? <Game envs={list} /> : <Empty title="No environments are registered" />)}
      </Await>
    </>
  );
}

function template(tool: Tool): string {
  const args = Object.fromEntries(Object.entries(tool.parameters).map(([k, v]) => [k, v.type === "integer" ? 20 : ""]));
  return `<tool>${JSON.stringify({ name: tool.name, arguments: args })}</tool>`;
}

function Game({ envs }: { envs: EnvInfo[] }) {
  const [env, setEnv] = useState(envs.find((e) => e.name === "sql")?.name ?? envs[0].name);
  const [seed, setSeed] = useState(0);
  const [difficulty, setDifficulty] = useState("1");
  const [split, setSplit] = useState("train");
  const [session, setSession] = useState<(Session & { env: string }) | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [result, setResult] = useState<Result | null>(null);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const input = useRef<HTMLTextAreaElement>(null);
  const tools = envs.find((e) => e.name === (session?.env ?? env))?.tools ?? [];

  const attempt = async (work: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await work();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setBusy(false);
  };
  const start = (task = seed) =>
    attempt(async () => {
      const s = await api.createSession(env, { seed: task, difficulty: Number(difficulty), split });
      setSession({ ...s, env });
      setSeed(task);
      setTurns([]);
      setResult(null);
      setDraft("");
    });
  const send = () => {
    if (!session || !draft.trim()) return;
    attempt(async () => {
      const r = await api.step(session.session_id, draft);
      setTurns((t) => [...t, { action: draft, reply: r.done ? null : r.observation }]);
      if (r.done) setResult({ success: !!r.info.success, reward: r.reward, info: r.info });
      setDraft("");
    });
  };
  useEffect(() => {
    if (session && !result) input.current?.focus();
  }, [session?.session_id, turns.length]);

  const insert = (text: string) => {
    setDraft(text);
    input.current?.focus();
  };
  return (
    <div className="playground">
      <form
        className="panel controls"
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          start();
        }}
      >
        <h2>Choose a task</h2>
        <Choice
          label="Environment"
          value={env}
          onChange={(e) => (setEnv(e), e === "market" && Number(difficulty) > 3 && setDifficulty("3"))}
          options={inOrder(envs.map((e) => e.name)).map((name) => ({ value: name, label: envText(name).short }))}
        />
        <p className="note">{envText(env).task || envs.find((e) => e.name === env)?.doc}</p>
        <label className="field">
          <span>Task number (seed)</span>
          <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value))))} />
        </label>
        <label className="field">
          <span>Difficulty</span>
          <select value={difficulty} onChange={(e) => setDifficulty(e.target.value)}>
            {(env === "market" ? ["1", "2", "3"] : ["1", "2", "3", "4", "5"]).map((d) => (
              <option key={d}>{d}</option>
            ))}
          </select>
        </label>
        <label className="field">
          <span>Task pool</span>
          <select value={split} onChange={(e) => setSplit(e.target.value)}>
            <option value="train">Training tasks</option>
            <option value="test">Held-out tasks</option>
          </select>
        </label>
        <button className="primary" disabled={busy}>
          {session ? "Start this task" : "Start"}
        </button>
      </form>

      <section className="stack" aria-label="Task">
        {error && <Failed what="the reply" error={error} />}
        {!session ? (
          <Empty title="No task yet">
            <p>Choose an environment and press Start. You get a question and a few tools; end with an answer.</p>
          </Empty>
        ) : (
          <>
            <blockquote className="question">
              <span className="tag">{envText(session.env).label}</span> {session.observation}
            </blockquote>
            <details className="panel">
              <summary>Instructions the model sees</summary>
              <pre>{session.system_prompt}</pre>
            </details>
            <div className="messages" aria-live="polite">
              {turns.map((t, i) => (
                <div key={i} className="exchange">
                  <div className="message assistant">
                    <b>You, turn {i + 1}</b>
                    <pre>{t.action}</pre>
                  </div>
                  {t.reply !== null && (
                    <div className={`message user${/^(Format )?[Ee]rror:/.test(t.reply) ? " bad" : ""}`}>
                      <b>Environment</b>
                      <Text text={t.reply || "(empty)"} />
                    </div>
                  )}
                </div>
              ))}
              {result && <Verdict result={result} onNext={() => start(seed + 1)} />}
            </div>
            {!result && (
              <form
                className="composer"
                onSubmit={(e) => {
                  e.preventDefault();
                  send();
                }}
              >
                <div className="tools" role="group" aria-label="Insert a tool call">
                  {tools.map((t) => (
                    <button type="button" key={t.name} title={t.description} onClick={() => insert(template(t))}>
                      <code>{t.name}</code>
                    </button>
                  ))}
                  <button type="button" onClick={() => insert("<answer></answer>")}>
                    <code>answer</code>
                  </button>
                  <span className="muted">{plural(session.max_turns - turns.length, "turn")} left</span>
                </div>
                <textarea
                  ref={input}
                  value={draft}
                  rows={4}
                  aria-label="Your message"
                  placeholder='<tool>{"name": "list_tables", "arguments": {}}</tool>'
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send();
                  }}
                />
                <button className="primary" disabled={busy || !draft.trim()}>
                  Send
                </button>
                <small className="muted">or press Ctrl+Enter</small>
              </form>
            )}
          </>
        )}
      </section>
    </div>
  );
}

function Verdict({ result, onNext }: { result: Result; onNext: () => void }) {
  const { gold, truncated } = result.info;
  return (
    <div className={`state result-box ${result.success ? "good" : "bad"}`}>
      <p>
        <Icon name={result.success ? "check" : "cross"} /> <b>{result.success ? "Solved" : truncated ? "Out of turns" : "Not solved"}</b>, reward{" "}
        {result.reward.toFixed(2)}
        {gold !== undefined && <>. Correct answer: {typeof gold === "string" ? gold : JSON.stringify(gold)}</>}
      </p>
      <button onClick={onNext}>Next task</button>
    </div>
  );
}
