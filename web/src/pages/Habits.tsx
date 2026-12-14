import { api, Habits as Data } from "../api";
import { Await, Empty } from "../components/States";
import { pct } from "../lib/format";
import { stageColor } from "../lib/models";
import { href } from "../lib/router";
import { useLoad } from "../lib/useLoad";

const sentence = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const NAMES: Record<string, string> = { sql: "First training set", sql_fixed: "Repaired training set" };

export default function Habits() {
  const data = useLoad(api.habits, []);
  return (
    <div className="stack">
      <header className="page-head">
        <h1>Habits</h1>
        <p>
          A grader can be right about every single answer, and training can still teach a wrong method. If a shortcut gives the right
          answer on all training tasks, it earns full reward and nothing removes it. The audit looks for such shortcuts before any
          GPU time is spent.
        </p>
      </header>
      <Await load={data} what="habits (the first time takes up to a minute)">
        {(d) => (
          <div className="stack">
            <Training data={d} />
            {d.models.length ? <Mistakes models={d.models} /> : <Empty title="No evaluation files with SQL tasks yet" />}
          </div>
        )}
      </Await>
    </div>
  );
}

function Training({ data }: { data: Data }) {
  const [first] = data.training;
  const habits = Object.keys(first.habits).sort(
    (a, b) => first.habits[a].punished_in_training - first.habits[b].punished_in_training,
  );
  return (
    <section className="panel" aria-labelledby="training">
      <div className="panel-head">
        <h2 id="training">What training punishes</h2>
        <p>Share of {first.tasks} SQL training tasks on which the habit gives a wrong answer</p>
      </div>
      <div className="scroll-x">
        <table className="data habits">
          <thead>
            <tr>
              <th scope="col">Habit</th>
              {data.training.map((t) => (
                <th scope="col" className="n" key={t.env}>
                  {NAMES[t.env] ?? t.env}
                </th>
              ))}
              <th scope="col" className="n">
                Cost on the test
              </th>
            </tr>
          </thead>
          <tbody>
            {habits.map((h) => (
              <tr key={h}>
                <th scope="row">{sentence(h)}</th>
                {data.training.map((t) => {
                  const share = t.habits[h]?.punished_in_training ?? 0;
                  return (
                    <td className={`n${share < 0.02 ? " bad" : ""}`} key={t.env}>
                      {share < 0.02 ? `${pct(share)}, never removed` : pct(share)}
                    </td>
                  );
                })}
                <td className="n">{Math.round(100 * first.habits[h].worst_test_cost)} points</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        Cost on the test: points lost on the held-out SQL tasks by a policy that has the habit and is otherwise perfect, at the
        difficulty where it hurts most. Both training sets share one test. The list of habits was written after reading model
        mistakes, so it explains these results and does not yet predict new ones.
      </p>
    </section>
  );
}

function Mistakes({ models }: { models: Data["models"] }) {
  const seen = new Map<string, number>();
  for (const m of models) for (const [h, n] of Object.entries(m.habits)) seen.set(h, (seen.get(h) ?? 0) + n);
  const habits = [...seen].sort((a, b) => b[1] - a[1]).map(([h]) => h);
  const base = (m: Data["models"][number]) => models.find((x) => x.family === m.family && x.recipe === "base")?.id;
  return (
    <section className="panel" aria-labelledby="mistakes">
      <div className="panel-head">
        <h2 id="mistakes">What the trained models do wrong</h2>
        <p>Failed SQL tasks whose wrong answer is exactly the one the habit gives</p>
      </div>
      <div className="scroll-x">
        <table className="data habits">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col" className="n">
                Failed
              </th>
              {habits.map((h) => (
                <th scope="col" className="n" key={h}>
                  {sentence(h)}
                </th>
              ))}
              <th scope="col" className="n">
                No answer
              </th>
              <th scope="col" className="n">
                Other
              </th>
              <th scope="col">Read one</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const top = Object.entries(m.habits).sort((a, b) => b[1] - a[1])[0]?.[0];
              const other = base(m);
              return (
                <tr key={m.id + m.env}>
                  <th scope="row">
                    <i className="swatch" style={{ background: stageColor(m) }} aria-hidden /> {m.family} {m.label}{" "}
                    <small>{m.detail}</small>
                  </th>
                  <td className="n">
                    {m.failed} of {m.attempts}
                  </td>
                  {habits.map((h) => (
                    <td className="n" key={h}>
                      {m.habits[h] ? <b>{m.habits[h]}</b> : 0}
                    </td>
                  ))}
                  <td className="n">{m.no_answer}</td>
                  <td className="n">{m.unexplained}</td>
                  <td>
                    {top && other && (
                      <a href={href("compare", { a: other, b: m.id, env: m.env, task: `${m.env}-2-${m.examples[top]}` })}>
                        Task {m.examples[top]}
                      </a>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="note">
        A match means the habit explains the mistake down to the number. It does not prove that the model worked that way, so read
        an example.
      </p>
    </section>
  );
}
