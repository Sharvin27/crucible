import type { Average, Model, ReadyModel, Results } from "../api";

export const isReady = (m: Model): m is ReadyModel => m.status === "ready";

/** Colour says how far training went: grey = untrained, light blue = SFT, strong blue = reinforcement learning. */
export function stageColor(m: { recipe: string | null }): string {
  if (m.recipe === "base") return "var(--stage-base)";
  if (m.recipe === "sft") return "var(--stage-sft)";
  return m.recipe ? "var(--stage-rl)" : "var(--ink-2)";
}

/** "SFT", or "Qwen3.5-9B SFT" when the two models on screen differ in size. */
export const shortName = (m: Model, other?: Model) =>
  other && other.family !== m.family ? `${m.family} ${m.short}` : m.short;

export const fullName = (m: Model) => `${m.family} · ${m.label}${m.detail ? ` (${m.detail})` : ""}`;

/** Scores are only comparable within one evaluation setting, so each setting gets its own table. */
export function bySetting(models: Model[]): ReadyModel[][] {
  const groups = new Map<string, ReadyModel[]>();
  for (const m of models.filter(isReady)) {
    const key = `${m.difficulty}|${m.k}`;
    groups.set(key, [...(groups.get(key) ?? []), m]);
  }
  return [...groups.values()].sort((a, b) => b.length - a.length);
}

export const averageAfter = (averages: Average[], id: string) =>
  averages.find((a) => a.members[a.members.length - 1] === id);

export type Headline = { family: string; stages: Model[]; scored: ReadyModel[]; average?: Average };

/** Base -> SFT -> SFT + GRPO for each model size that has a score; the most complete (then largest) size comes first. */
export function headlines(results: Results): Headline[] {
  const main = bySetting(results.models)[0] ?? [];
  const families = [...new Set(main.map((m) => m.family))];
  return families
    .map((family) => {
      const stages = results.models.filter(
        (m) =>
          m.family === family &&
          ["base", "sft", "grpo"].includes(m.recipe ?? "") &&
          !m.variant &&
          (!isReady(m) || main.includes(m)),
      );
      const average = results.averages.find((a) => stages.some((m) => a.members.includes(m.id)));
      return { family, stages, average, scored: stages.filter(isReady) };
    })
    .sort((a, b) => b.scored.length - a.scored.length || families.indexOf(b.family) - families.indexOf(a.family));
}

/** Untrained model against the furthest trained one: the default pair for the side-by-side page. */
export function defaultPair(results: Results): [ReadyModel, ReadyModel] | null {
  const single = (ms: ReadyModel[]) => ms.filter((m) => m.k === 1);
  const scored = single(headlines(results)[0]?.scored ?? []);
  if (scored.length >= 2) return [scored[0], scored.find((m) => m.recipe === "grpo") ?? scored[scored.length - 1]];
  const any = single(results.models.filter(isReady));
  return any.length >= 2 ? [any[0], any[1]] : null;
}
