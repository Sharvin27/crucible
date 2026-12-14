/** 0.4650 -> "46.5%", 1 -> "100%", 0 -> "0%". */
export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits).replace(/\.0+$/, "")}%`;

export const range = (lo: number, hi: number) => `${(lo * 100).toFixed(1)} to ${(hi * 100).toFixed(1)}%`;

/** Compact number for metric axes and tables. */
export function num(v: number): string {
  if (v === 0) return "0";
  const size = Math.abs(v);
  if (size >= 1000) return Math.round(v).toLocaleString("en-US");
  if (size >= 10) return v.toFixed(1);
  return size >= 0.001 ? String(Number(v.toFixed(3))) : v.toExponential(1);
}

export const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

/** Last part of a model path or hub id: "Qwen/Qwen3.5-2B" -> "Qwen3.5-2B". */
export const baseName = (path: unknown) => (typeof path === "string" ? path.split(/[\\/]/).filter(Boolean).pop() ?? "" : "");
