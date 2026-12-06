import { useEffect, useState } from "react";
import { api, EnvInfo, StepResult } from "../api";

type Turn = { role: "task" | "agent" | "env" | "done"; text: string };

/** Human-in-the-loop playground: act as the agent against any environment, exactly as the policy sees it. */
export default function Playground() {
  const [envs, setEnvs] = useState<EnvInfo[]>([]);
  const [env, setEnv] = useState("sql");
  const [seed, setSeed] = useState(0);
  const [difficulty, setDifficulty] = useState(1);
  const [split, setSplit] = useState("train");
  const [sid, setSid] = useState<string | null>(null);
  const [system, setSystem] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [action, setAction] = useState("");
  const [done, setDone] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    api.envs().then(setEnvs).catch((e) => setErr(String(e)));
  }, []);
  const info = envs.find((e) => e.name === env);

  const start = async () => {
    setErr("");
    try {
      const r = await api.createSession(env, { seed, difficulty, split });
      setSid(r.session_id);
      setSystem(r.system_prompt);
      setTurns([{ role: "task", text: r.observation }]);
      setDone(false);
    } catch (e) {
      setErr(String(e));
    }
  };

  const send = async (text = action) => {
    if (!sid || !text.trim()) return;
    try {
      const r: StepResult = await api.step(sid, text);
      const next: Turn[] = [...turns, { role: "agent", text }];
      if (r.done) {
        const info = { ...r.info } as Record<string, unknown>;
        delete info.tool_calls;
        next.push({ role: "done", text: `reward = ${r.reward.toFixed(3)}\n${JSON.stringify(info, null, 2)}` });
        setDone(true);
      } else next.push({ role: "env", text: r.observation });
      setTurns(next);
      setAction("");
    } catch (e) {
      setErr(String(e));
    }
  };

  const template = (tool: string, params: Record<string, unknown>) => {
    const args = Object.fromEntries(Object.entries(params).map(([k, v]: any) => [k, v.type === "integer" ? 20 : ""]));
    setAction(`<tool>${JSON.stringify({ name: tool, arguments: args })}</tool>`);
  };

  return (
    <div className="playground">
      <aside className="panel">
        <h3>Environment</h3>
        <label>env
          <select value={env} onChange={(e) => setEnv(e.target.value)}>
            {envs.map((e) => <option key={e.name}>{e.name}</option>)}
          </select>
        </label>
        <label>seed <input type="number" value={seed} onChange={(e) => setSeed(+e.target.value)} /></label>
        <label>difficulty
          <select value={difficulty} onChange={(e) => setDifficulty(+e.target.value)}>
            {[1, 2, 3].map((d) => <option key={d}>{d}</option>)}
          </select>
        </label>
        <label>split
          <select value={split} onChange={(e) => setSplit(e.target.value)}>
            <option>train</option><option>test</option>
          </select>
        </label>
        <button className="primary" onClick={start}>Start episode</button>
        {info && (
          <>
            <p className="muted small">{info.doc}</p>
            <h4>Tools</h4>
            {info.tools.map((t) => (
              <button key={t.name} className="toolbtn" title={t.description} onClick={() => template(t.name, t.parameters)}>
                {t.name}
              </button>
            ))}
            <button className="toolbtn" onClick={() => setAction("<answer></answer>")}>answer</button>
          </>
        )}
        {err && <p className="error">{err}</p>}
      </aside>
      <section className="content">
        {system && (
          <details className="panel">
            <summary>System prompt (what the policy sees)</summary>
            <pre>{system}</pre>
          </details>
        )}
        <div className="chat">
          {turns.map((t, i) => (
            <div key={i} className={`msg ${t.role}`}>
              <b>{t.role}</b>
              <pre>{t.text}</pre>
            </div>
          ))}
        </div>
        {sid && !done && (
          <div className="composer">
            <textarea
              value={action}
              rows={4}
              placeholder='<tool>{"name": "list_tables", "arguments": {}}</tool>'
              onChange={(e) => setAction(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send();
              }}
            />
            <button className="primary" onClick={() => send()}>Step (Ctrl+Enter)</button>
          </div>
        )}
      </section>
    </div>
  );
}
