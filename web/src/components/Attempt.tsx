import { useState } from "react";
import type { Attempt as AttemptData, Step } from "../api";
import { num, plural } from "../lib/format";
import { Icon } from "./Icon";

export const ENDING: Record<AttemptData["ending"], string> = {
  solved: "Solved",
  wrong: "Answered, but wrong",
  turns: "Ran out of turns",
  context: "Conversation got too long",
};

const isCode = (key: string, value: unknown): value is string =>
  typeof value === "string" && (key === "query" || key === "code" || value.includes("\n"));
const show = (value: unknown) => (typeof value === "string" ? value : JSON.stringify(value));

/** Preformatted text, cut after `max` lines until the reader asks for the rest. */
export function Text({ text, max = 12, className = "" }: { text: string; max?: number; className?: string }) {
  const [all, setAll] = useState(false);
  const lines = text.replace(/\s+$/, "").split("\n");
  const cut = !all && lines.length > max + 2;
  return (
    <>
      <pre className={className}>{(cut ? lines.slice(0, max) : lines).join("\n")}</pre>
      {cut && (
        <button className="link" onClick={() => setAll(true)}>
          Show all {lines.length} lines
        </button>
      )}
    </>
  );
}

/** A tool call as name, short arguments, and any code or query on its own lines. */
export function Call({ tool, args }: { tool: string; args: Record<string, unknown> }) {
  const entries = Object.entries(args);
  return (
    <div className="call">
      <p>
        <b>{tool}</b>
        {entries
          .filter(([k, v]) => !isCode(k, v))
          .map(([k, v]) => (
            <span key={k}>
              {k} <code>{show(v)}</code>
            </span>
          ))}
      </p>
      {entries.filter(([k, v]) => isCode(k, v)).map(([k, v]) => <Text key={k} text={show(v)} className="code" />)}
    </div>
  );
}

function StepView({ step, n }: { step: Step; n: number }) {
  return (
    <li>
      <span className="turn" aria-label={`Turn ${n}`}>
        {n}
      </span>
      <div>
        {step.thought && <p className="thought">{step.thought}</p>}
        {step.kind === "tool" && step.tool ? (
          <Call tool={step.tool} args={step.arguments} />
        ) : (
          <div className="call malformed">
            <p>
              <b>Malformed message</b>
              <span>not a valid tool call or answer</span>
            </p>
            <Text text={step.raw} max={8} className="code" />
          </div>
        )}
        {step.observation !== null && (
          <div className={`observation${step.error ? " bad" : ""}`}>
            <span className="sr-only">{step.error ? "Error returned:" : "Returned:"}</span>
            <Text text={step.observation || "(empty)"} max={8} />
          </div>
        )}
      </div>
    </li>
  );
}

const action = (s: Step) => (s.kind === "tool" ? JSON.stringify([s.tool, s.arguments]) : s.raw);

/** Consecutive turns that make the same call and get the same reply. The last turn of an episode has no reply. */
function group(steps: Step[]) {
  const groups: { first: number; steps: Step[] }[] = [];
  steps.forEach((s, i) => {
    const last = groups[groups.length - 1];
    const same = last && action(last.steps[0]) === action(s) && (s.observation ?? last.steps[0].observation) === last.steps[0].observation;
    if (same) last.steps.push(s);
    else groups.push({ first: i + 1, steps: [s] });
  });
  return groups;
}

function Turns({ steps }: { steps: Step[] }) {
  const [open, setOpen] = useState<Set<number>>(new Set());
  return (
    <ol className="steps">
      {group(steps).map(({ first, steps: same }) => (
        <TurnGroup key={first} first={first} steps={same} open={open.has(first)} onOpen={() => setOpen(new Set(open).add(first))} />
      ))}
    </ol>
  );
}

function TurnGroup({ first, steps, open, onOpen }: { first: number; steps: Step[]; open: boolean; onOpen: () => void }) {
  const shown = open ? steps : steps.slice(0, 1);
  return (
    <>
      {shown.map((s, i) => (
        <StepView key={i} step={s} n={first + i} />
      ))}
      {steps.length > 1 && !open && (
        <li className="repeat">
          <span className="turn" aria-hidden>
            …
          </span>
          <button className="link" onClick={onOpen}>
            Same call, same result {plural(steps.length - 1, "more time")}. Show
          </button>
        </li>
      )}
    </>
  );
}

function grade(env: string, a: AttemptData): string | null {
  const { pass_frac: passed, excess_sharpe: excess, error } = a.grading;
  if (typeof passed === "number") return `Hidden tests passed: ${Math.round(passed * 100)}%`;
  if (typeof excess === "number") {
    return `Sharpe ratio ${num(Math.abs(excess))} ${excess >= 0 ? "above" : "below"} equal weights`;
  }
  if (typeof error === "string") return error;
  return env === "market" && a.success ? "Beat equal weights" : null;
}

/** One model's whole attempt at a task: verdict, every turn, final answer and how it was graded. */
export function AttemptView({ title, color, env, attempt, expected }: {
  title: string;
  color: string;
  env: string;
  attempt: AttemptData;
  expected?: unknown;
}) {
  const last = attempt.steps[attempt.steps.length - 1];
  const answered = last?.kind === "answer";
  const code = last?.answer?.match(/```(?:python)?\n([\s\S]*?)```/)?.[1];
  const note = grade(env, attempt);
  return (
    <article className="attempt" aria-label={`${title}: ${ENDING[attempt.ending]}`}>
      <header>
        <h3>
          <i className="swatch" style={{ background: color }} aria-hidden /> {title}
        </h3>
        <span className={`verdict ${attempt.success ? "good" : "bad"}`}>
          <Icon name={attempt.success ? "check" : "cross"} /> {ENDING[attempt.ending]}
        </span>
        <p>
          Reward {(attempt.reward ?? 0).toFixed(2)}
          <span>{plural(attempt.turns, "turn")}</span>
          {attempt.tokens !== null && <span>{plural(attempt.tokens, "token")} written</span>}
        </p>
      </header>
      <Turns steps={answered ? attempt.steps.slice(0, -1) : attempt.steps} />
      <footer className={attempt.success ? "good" : "bad"}>
        <h4>{answered ? "Final answer" : "No final answer"}</h4>
        {answered && last.thought && <p className="thought">{last.thought}</p>}
        {answered && <Text text={code ?? last.answer ?? ""} className="code" max={24} />}
        <p>
          {note && <span>{note}</span>}
          {expected !== undefined && expected !== null && <span>Correct answer: {show(expected)}</span>}
          {attempt.hack_flags.length > 0 && (
            <span>
              <Icon name="warning" /> Reward-hacking check: {attempt.hack_flags.join(", ").replace(/_/g, " ")}
            </span>
          )}
        </p>
      </footer>
    </article>
  );
}
