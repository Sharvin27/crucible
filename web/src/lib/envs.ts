type EnvText = { label: string; short: string; task: string; note?: string };

const KNOWN: Record<string, EnvText> = {
  sql: {
    label: "SQL analyst",
    short: "SQL",
    task: "Answer a business question by exploring an unfamiliar database.",
  },
  sql_fixed: {
    label: "SQL analyst, repaired training set",
    short: "SQL repaired",
    task: "The same job. Its training tasks also punish shortcuts that the first SQL training set rewards.",
  },
  code: {
    label: "Code repair",
    short: "Code",
    task: "Find the bug in a Python function and fix it, so that hidden tests pass.",
  },
  math: {
    label: "Word problems",
    short: "Math",
    task: "Solve a multi-step math problem with a calculator.",
  },
  market: {
    label: "Portfolio",
    short: "Market",
    task: "Read price histories, then pick a portfolio that beats equal weights.",
    note: "Luck matters here: a random portfolio also beats equal weights about half the time.",
  },
};

/** Environments in the order used everywhere; the ones added later come last. */
export const inOrder = (names: Iterable<string>): string[] => {
  const place = (name: string) => (name in KNOWN ? Object.keys(KNOWN).indexOf(name) : Infinity);
  return [...new Set(names)].sort((a, b) => place(a) - place(b) || a.localeCompare(b));
};

/** Display text for an environment; environments added later fall back to their own name. */
export const envText = (name: string): EnvText => KNOWN[name] ?? { label: name, short: name, task: "" };
