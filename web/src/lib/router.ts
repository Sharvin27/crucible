import { useEffect, useState } from "react";

export const PAGES = {
  overview: "Overview",
  models: "Models",
  compare: "Side by side",
  habits: "Habits",
  runs: "Runs",
  playground: "Playground",
  jobs: "Jobs",
} as const;
export type Page = keyof typeof PAGES;
export type Params = Record<string, string>;
export type Route = { page: Page; params: Params };

/** Link target for a page, e.g. #/compare?a=x&b=y. The overview lives at #/. */
export function href(page: Page, params: Params = {}): string {
  const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== "")).toString();
  return `#/${page === "overview" ? "" : page}${query ? `?${query}` : ""}`;
}

function read(): Route {
  const [path, query] = location.hash.replace(/^#\/?/, "").split("?");
  const page = path in PAGES ? (path as Page) : "overview";
  return { page, params: Object.fromEntries(new URLSearchParams(query ?? "")) };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const update = () => setRoute(read());
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}

/** Change the address without adding a step to the browser history (used by filters). */
export function replaceRoute(page: Page, params: Params) {
  location.replace(href(page, params));
}
